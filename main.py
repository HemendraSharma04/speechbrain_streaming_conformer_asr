import logging
import tempfile
import torchaudio
import numpy as np
import torch
import time
import wave
import json
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from speechbrain.inference.ASR import StreamingASR
from speechbrain.utils.dynamic_chunk_training import DynChunkTrainConfig

# --- Configuration ---
logging.basicConfig(level=logging.INFO)

# --- Model Loading ---
ASR_MODEL = None
# This config should match your model's training.
# The user provided DynChunkTrainConfig(24, 4)
DYN_CHUNK_CONFIG = DynChunkTrainConfig(24, 4)

# Audio configuration - adjust these based on your client's audio format
SAMPLE_RATE = 16000  # 16kHz
CHANNELS = 1         # Mono
SAMPLE_WIDTH = 2     # 16-bit (2 bytes per sample)
CHUNK_SIZE = 16000

# Audio format specification
AUDIO_FORMAT = "LINEAR16"  # Linear 16-bit PCM
AUDIO_ENCODING = {
    "format": AUDIO_FORMAT,
    "sample_rate": SAMPLE_RATE,
    "channels": CHANNELS,
    "sample_width": SAMPLE_WIDTH,
    "description": "Linear 16-bit PCM (signed 16-bit little-endian)"
}

def load_model():
    """Load the ASR model once at startup."""
    global ASR_MODEL
    try:
        logging.info("Loading Streaming ASR model...")
        ASR_MODEL = StreamingASR.from_hparams(
            source="speechbrain/asr-streaming-conformer-librispeech",
            savedir="pretrained_models/asr-streaming-conformer-librispeech"
)
        logging.info("Streaming ASR model loaded successfully.")
    except FileNotFoundError:
        logging.error("Model files not found in the current directory.")
        logging.error("Please make sure 'hyperparams.yaml', 'model.ckpt', and other necessary files are present.")
    except Exception as e:
        logging.error(f"An unexpected error occurred while loading the model: {e}")

def create_wav_file_from_raw_audio(raw_audio_data, output_path):
    """Create a proper WAV file from raw audio bytes."""
    try:
        with wave.open(output_path, 'wb') as wav_file:
            wav_file.setnchannels(CHANNELS)
            wav_file.setsampwidth(SAMPLE_WIDTH)
            wav_file.setframerate(SAMPLE_RATE)
            wav_file.writeframes(raw_audio_data)
        logging.info(f"Created WAV file: {output_path} with {len(raw_audio_data)} bytes")
        return True
    except Exception as e:
        logging.error(f"Error creating WAV file: {e}")
        return False

def raw_audio_to_tensor(raw_audio_data):
    """
    Convert raw audio bytes to torch tensor.
    Expects LINEAR16 format (16-bit signed little-endian PCM).
    
    Args:
        raw_audio_data (bytes): Raw audio data in LINEAR16 format
        
    Returns:
        torch.Tensor: Normalized audio tensor in range [-1, 1]
    """
    try:
        # Convert bytes to numpy array (16-bit signed integers)
        audio_array = np.frombuffer(raw_audio_data, dtype=np.int16)
        
        # Convert to float and normalize to [-1, 1]
        audio_tensor = torch.from_numpy(audio_array).float() / 32768.0
        
        # Normalize amplitude
        if len(audio_tensor) > 0:
            audio_tensor /= max(1, torch.max(torch.abs(audio_tensor)).item())
        
        return audio_tensor
    except Exception as e:
        logging.error(f"Error converting raw audio to tensor: {e}")
        return None

# --- FastAPI Application ---
app = FastAPI(on_startup=[load_model])

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins
    allow_credentials=True,
    allow_methods=["*"],  # Allows all methods
    allow_headers=["*"],  # Allows all headers
    expose_headers=["*"]  # Expose all headers
)

# Add WebSocket middleware
@app.middleware("http")
async def add_websocket_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, PUT, DELETE, OPTIONS, WebSocket"
    response.headers["Access-Control-Allow-Headers"] = "*"
    return response

@app.get("/")
async def root():
    return {"message": "Raw Audio Streaming ASR server is running. Connect via WebSocket to /ws/listen or /ws/listen-bulk"}

@app.post("/v1/listen")
async def listen_endpoint(request: Request):
    """
    RESTful endpoint for transcribing raw audio data.
    """
    if ASR_MODEL is None:
        raise HTTPException(status_code=503, detail="ASR model is not available")

    audio_bytes = await request.body()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="No audio data received in the request body.")

    logging.info(f"Processing {len(audio_bytes)} bytes of raw audio from POST request.")

    try:
        # Create a temporary WAV file from raw audio data
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmpfile:
            if create_wav_file_from_raw_audio(audio_bytes, tmpfile.name):
                # Transcribe the temporary file
                result = ASR_MODEL.transcribe_file(tmpfile.name, DYN_CHUNK_CONFIG)
                
                logging.info(f"Transcription result: {result}")
                # Mimic the Deepgram response structure
                return {
                    "results": {
                        "channels": [{
                            "alternatives": [{
                                "transcript": result,
                                "confidence": None, # SpeechBrain doesn't provide this directly
                            }]
                        }]
                    }
                }
            else:
                raise HTTPException(status_code=500, detail="Failed to create WAV file from raw audio")

    except Exception as e:
        logging.error(f"Error during transcription: {e}")
        raise HTTPException(status_code=500, detail=f"Error during transcription: {e}")

@app.websocket("/ws/listen")
async def websocket_endpoint(websocket: WebSocket):
    """
    WebSocket endpoint for streaming ASR (chunk-by-chunk processing) with raw audio.
    """
    start_time = time.time()
    await websocket.accept()
    logging.info("WebSocket connection accepted for streaming endpoint (raw audio).")

    if ASR_MODEL is None:
        logging.warning("ASR model not loaded. Closing connection.")
        await websocket.close(code=1011, reason="ASR model is not available")
        return

    # Create a new streaming context for this connection
    streaming_context = ASR_MODEL.make_streaming_context(DYN_CHUNK_CONFIG)
    logging.info("Created new streaming context for connection.")
    
    # Get the chunk size in frames for buffering
    chunk_size_frames = ASR_MODEL.get_chunk_size_frames(DYN_CHUNK_CONFIG)
    logging.info(f"Chunk size in frames: {chunk_size_frames}")
    
    # Initialize audio buffer
    audio_buffer = torch.tensor([], dtype=torch.float32)
    full_transcript = ""
    processing_start_time = None

    try:
        finalize_requested = False
        while True:
            try:
                # Receive message - can be bytes (audio) or text (JSON signals)
                message = await websocket.receive()
                
                # Log message type for debugging
                msg_type = message.get("type", "unknown")
                logging.debug(f"Received message type: {msg_type}, keys: {list(message.keys())}")
                
                # Handle WebSocket close/disconnect message
                if msg_type == "websocket.disconnect":
                    logging.info("WebSocket disconnect message received.")
                    break
                
                # Handle text messages (JSON signals like finalize)
                if "text" in message:
                    try:
                        signal = json.loads(message["text"])
                        if signal.get("from_finalize") and signal.get("is_end"):
                            logging.info("Finalize signal received from client.")
                            finalize_requested = True
                            # Continue to process remaining audio buffer
                            break
                    except json.JSONDecodeError:
                        logging.warning(f"Received invalid JSON text message: {message.get('text', '')}")
                    continue
                
                # Handle binary messages (audio data)
                if "bytes" in message:
                    data = message["bytes"]
                    if not data:
                        logging.info("Empty audio data received, ending stream.")
                        break

                    if processing_start_time is None:
                        processing_start_time = time.time()

                    # Convert raw audio bytes to tensor
                    audio_chunk = raw_audio_to_tensor(data)
                    if audio_chunk is None:
                        continue
                    
                    # Add to buffer
                    audio_buffer = torch.cat([audio_buffer, audio_chunk])
                    
                    logging.debug(f"Audio buffer size: {audio_buffer.size(0)}, chunk size needed: {chunk_size_frames}")

                    # Process chunks when we have enough audio
                    while audio_buffer.size(0) >= chunk_size_frames:
                        # Extract one chunk
                        chunk = audio_buffer[:chunk_size_frames]
                        audio_buffer = audio_buffer[chunk_size_frames:]
                        
                        # Add batch dimension [batch, time]
                        chunk = chunk.unsqueeze(0)
                        
                        logging.debug(f"Processing chunk with shape: {chunk.shape}")

                        # Process the chunk using transcribe_chunk
                        with torch.no_grad():
                            transcribed = ASR_MODEL.transcribe_chunk(streaming_context, chunk)
                            
                            if transcribed and transcribed[0]:  # transcribed is a list of strings
                                full_transcript += transcribed[0]
                                logging.info(f"Intermediate transcript: {full_transcript}")
                                try:
                                    await websocket.send_json({
                                        "transcript": full_transcript,
                                        "is_final": False,
                                        "method": "streaming"
                                    })
                                except Exception as send_error:
                                    logging.error(f"Error sending intermediate transcript: {send_error}")
                                    raise
                    continue
                else:
                    # Unknown message type - log and skip
                    logging.warning(f"Received unexpected message type: {msg_type}, message keys: {list(message.keys())}")
                    continue

            except WebSocketDisconnect:
                logging.info("WebSocket disconnected by client.")
                break
            except Exception as receive_error:
                logging.error(f"Error receiving message: {receive_error}")
                import traceback
                logging.error(f"Traceback: {traceback.format_exc()}")
                break

        # Process any remaining audio in buffer
        if audio_buffer.size(0) > 0:
            chunk = audio_buffer.unsqueeze(0)  # Add batch dimension
            with torch.no_grad():
                transcribed = ASR_MODEL.transcribe_chunk(streaming_context, chunk)
                if transcribed and transcribed[0]:
                    full_transcript += transcribed[0]

        # Calculate timing
        end_time = time.time()
        total_time = end_time - start_time
        processing_time = end_time - (processing_start_time or start_time)

        # Send final transcript
        logging.info(f"Streaming method - Total time: {total_time:.2f}s, Processing time: {processing_time:.2f}s")
        logging.info(f"Final transcript: {full_transcript}")
        
        try:
            final_response = {
                "transcript": full_transcript,
                "is_final": True,
                "method": "streaming",
                "timing": {
                    "total_time": total_time,
                    "processing_time": processing_time
                }
            }
            
            # Include from_finalize flag if client requested finalization
            if finalize_requested:
                final_response["from_finalize"] = True
                final_response["is_end"] = True
            
            await websocket.send_json(final_response)
        except Exception as send_error:
            logging.error(f"Error sending final transcript: {send_error}")
            # Connection might be closed, that's okay

    except WebSocketDisconnect:
        logging.info("WebSocket disconnected unexpectedly.")
    except Exception as e:
        logging.error(f"An error occurred in the websocket loop: {e}")
        logging.error(f"Error details: {str(e)}")
        import traceback
        logging.error(f"Traceback: {traceback.format_exc()}")
    finally:
        # Ensure WebSocket is properly closed
        try:
            await websocket.close()
        except Exception:
            pass  # Connection might already be closed
 