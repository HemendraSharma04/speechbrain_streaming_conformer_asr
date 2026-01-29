import asyncio
import websockets
import time
import logging
import argparse
import wave
import numpy as np
import json
from concurrent.futures import ProcessPoolExecutor

# --- Configuration ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
# uv run python load_test.py --server-chunk-frame 3828 --inactivity-timeout 3 --num-clients 1
# Default values
DEFAULT_URI = "ws://localhost:8000/ws/listen"
DEFAULT_NUM_CLIENTS = 10
DEFAULT_AUDIO_PATH = "harvard_16k.wav"
DEFAULT_CHUNK_SIZE = 320  # bytes
DEFAULT_SAMPLE_RATE = 8000
DEFAULT_SAMPLE_WIDTH = 2 # 16-bit
DEFAULT_CHANNELS = 1

async def run_client(client_id: int, uri: str, audio_path: str, chunk_size: int, server_chunk_frames: int, timeout: int, inactivity_timeout: int = 60, audio_duration: float = 4.95):
    """Simulates a single WebSocket client streaming audio with proper finalization handling."""
    logging.info(f"[Client {client_id}] Connecting to {uri}")
    
    try:
        async with websockets.connect(uri) as websocket:
            logging.info(f"[Client {client_id}] Connected.")
            
            try:
                with wave.open(audio_path, 'rb') as wf:
                    # Check if audio format matches server expectations
                    if wf.getframerate() != DEFAULT_SAMPLE_RATE or wf.getsampwidth() != DEFAULT_SAMPLE_WIDTH or wf.getnchannels() != DEFAULT_CHANNELS:
                        logging.warning(f"[Client {client_id}] Audio file format does not match server's expected format.")
                    
                    start_time = time.time()
                    first_chunk_sent = False
                    
                    # Stream audio chunks and send finalize before last chunk
                    chunk_interval = 0.02  # 100ms
                    chunk_count = 0
                    total_chunks = 0
                    
                    # First, count total chunks to know when we're at the last one
                    with wave.open(audio_path, 'rb') as wf_count:
                        while True:
                            data = wf_count.readframes(chunk_size // DEFAULT_SAMPLE_WIDTH)
                            if not data:
                                break
                            total_chunks += 1
                    
                    logging.info(f"[Client {client_id}] Total chunks to send: {total_chunks}")
                    
                    # Now stream audio chunks
                    with wave.open(audio_path, 'rb') as wf:
                        while True:
                            data = wf.readframes(chunk_size // DEFAULT_SAMPLE_WIDTH)
                            if not data:
                                break
                            
                            chunk_count += 1
                            
                            # Send finalize signal before the last chunk
                            if chunk_count == total_chunks:
                                logging.info(f"[Client {client_id}] Sending finalize signal before last chunk ({chunk_count}/{total_chunks})")
                                try:
                                    finalize_signal = {"from_finalize": True, "is_end": True}
                                    await websocket.send(json.dumps(finalize_signal))
                                    logging.info(f"[Client {client_id}] Sent 'from_finalize' signal with is_end=True.")
                                except Exception as e:
                                    logging.error(f"[Client {client_id}] Error sending finalize signal: {e}")
                            
                            # Send the audio chunk
                            await websocket.send(data)
                            if not first_chunk_sent:
                                first_chunk_sent = True
                                logging.info(f"[Client {client_id}] First audio chunk sent. Inactivity timer active.")
                            logging.info(f"[Client {client_id}] Sent chunk {chunk_count}/{total_chunks} ({len(data)} bytes)")
                            await asyncio.sleep(chunk_interval)

                    logging.info(f"[Client {client_id}] Finished sending audio data.")

                    # Receive responses with proper handling of from_finalize and final transcripts
                    final_transcript = ""
                    ttfb = None
                    first_message_time = None
                    server_processing_time = None
                    received_from_finalize_ack = False
                    received_final_transcript = False
                    
                    # Track chunk processing timing
                    chunk_timestamps = []
                    chunk_processing_times = []  # Time between chunks
                    second_last_chunk_time = None
                    final_chunk_time = None
                    chunk_processing_latency = None
                    first_chunk_received_time = None
                    
                    while not received_final_transcript:
                        try:
                            # Use inactivity timeout for response waiting
                            response_str = await asyncio.wait_for(websocket.recv(), timeout=float(inactivity_timeout))
                            
                            if first_message_time is None:
                                first_message_time = time.time()
                                ttfb = first_message_time - start_time

                            response = json.loads(response_str)
                            
                            # Track chunk processing timing with higher precision
                            current_time = time.time()
                            chunk_timestamps.append(current_time)
                            chunk_number = len(chunk_timestamps)
                            timestamp_str = time.strftime("%H:%M:%S.%f", time.localtime(current_time))[:-3]  # Include milliseconds
                            
                            # Calculate time since first chunk
                            if first_chunk_received_time is None:
                                first_chunk_received_time = current_time
                                time_since_first = 0.0
                            else:
                                time_since_first = current_time - first_chunk_received_time
                            
                            # Calculate time between chunks (excluding connection time)
                            if len(chunk_timestamps) > 1:
                                chunk_processing_time = current_time - chunk_timestamps[-2]
                                # Only add if processing time is meaningful (> 0.001s to avoid precision issues)
                                if chunk_processing_time > 0.001:
                                    chunk_processing_times.append(chunk_processing_time)
                                    logging.info(f"[Client {client_id}] Meaningful chunk processing time: {chunk_processing_time:.6f}s")
                                else:
                                    logging.info(f"[Client {client_id}] Chunk processed too fast to measure accurately: {chunk_processing_time:.6f}s")
                            else:
                                chunk_processing_time = 0.0
                                # For first chunk, don't include connection time - just mark as first response
                                if first_chunk_sent:
                                    # Don't add first chunk time to processing times (it includes connection overhead)
                                    logging.info(f"[Client {client_id}] First response received (includes connection time)")
                            
                            # Handle different response types based on server logic
                            if response.get("from_finalize") and not response.get("is_final"):
                                # This is the 'from_finalize' acknowledgment for empty final transcript
                                logging.info(f"[Client {client_id}] [{timestamp_str}] Chunk #{chunk_number}: Received 'from_finalize' ack for empty final transcript.")
                                received_from_finalize_ack = True
                                received_final_transcript = True
                                final_transcript = response.get("transcript", "")
                                
                                # Calculate final chunk processing latency
                                if len(chunk_timestamps) >= 2:
                                    final_chunk_time = current_time
                                    second_last_chunk_time = chunk_timestamps[-2]
                                    chunk_processing_latency = final_chunk_time - second_last_chunk_time
                                    second_last_timestamp = time.strftime("%H:%M:%S", time.localtime(second_last_chunk_time))
                                    logging.info(f"[Client {client_id}] Final chunk processing latency: {chunk_processing_latency:.3f}s (from {second_last_timestamp} to {timestamp_str})")
                                
                            elif response.get("is_final") and response.get("from_finalize"):
                                # This is the final transcript from client finalization with remaining audio buffer
                                final_transcript = response.get("transcript", "")
                                is_end = response.get("is_end", False)
                                logging.info(f"[Client {client_id}] [{timestamp_str}] Chunk #{chunk_number}: Final transcript (client finalized, is_end={is_end}): '{final_transcript}'")
                                received_from_finalize_ack = True  # Mark that we received from_finalize acknowledgment
                                received_final_transcript = True
                                
                                # Calculate final chunk processing latency
                                if len(chunk_timestamps) >= 2:
                                    final_chunk_time = current_time
                                    second_last_chunk_time = chunk_timestamps[-2]
                                    chunk_processing_latency = final_chunk_time - second_last_chunk_time
                                    second_last_timestamp = time.strftime("%H:%M:%S", time.localtime(second_last_chunk_time))
                                    logging.info(f"[Client {client_id}] Final chunk processing latency: {chunk_processing_latency:.3f}s (from {second_last_timestamp} to {timestamp_str})")
                                
                            elif response.get("is_final") and not response.get("from_finalize"):
                                # This is the final transcript from server timeout (no client finalization)
                                final_transcript = response.get("transcript", "")
                                server_timing = response.get("timing", {})
                                server_processing_time = server_timing.get("processing_time")
                                logging.info(f"[Client {client_id}] [{timestamp_str}] Chunk #{chunk_number}: Final transcript (server timeout): '{final_transcript}'")
                                received_final_transcript = True
                                
                                # Calculate final chunk processing latency
                                if len(chunk_timestamps) >= 2:
                                    final_chunk_time = current_time
                                    second_last_chunk_time = chunk_timestamps[-2]
                                    chunk_processing_latency = final_chunk_time - second_last_chunk_time
                                    second_last_timestamp = time.strftime("%H:%M:%S", time.localtime(second_last_chunk_time))
                                    logging.info(f"[Client {client_id}] Final chunk processing latency: {chunk_processing_latency:.3f}s (from {second_last_timestamp} to {timestamp_str})")
                                
                            else:
                                # Intermediate transcript
                                logging.info(f"[Client {client_id}] [{timestamp_str}] Chunk #{chunk_number} (+{time_since_first:.3f}s): Intermediate transcript: '{response.get('transcript', '')}' (processing: {chunk_processing_time:.3f}s)")
                                
                            # Debug: Log chunk processing times array
                            logging.info(f"[Client {client_id}] Debug - Chunk processing times so far: {[f'{t:.3f}s' for t in chunk_processing_times]}")

                        except asyncio.TimeoutError:
                            logging.error(f"[Client {client_id}] Timed out waiting for final transcript (timeout: {inactivity_timeout}s).")
                            break
                    
                    end_time = time.time()
                    total_time = end_time - start_time
                    logging.info(f"[Client {client_id}] Connection closed. Total time: {total_time:.2f}s")
                    
                    avg_chunk_processing_time = sum(chunk_processing_times) / len(chunk_processing_times) if chunk_processing_times else 0
                    
                    # Calculate Real-Time Factor (RTF) using actual audio duration
                    rtf = 0
                    if total_time > 0:
                        rtf = audio_duration / total_time
                        logging.info(f"[Client {client_id}] RTF Calculation: Audio Duration ({audio_duration}s) / Total Time ({total_time:.2f}s) = {rtf:.2f}x")

                    return {
                        "client_id": client_id,
                        "status": "success",
                        "total_time": total_time,
                        "ttfb": ttfb,
                        "server_processing_time": server_processing_time,
                        "transcript": final_transcript,
                        "received_from_finalize_ack": received_from_finalize_ack,
                        "chunk_processing_latency": chunk_processing_latency,
                        "total_chunks_processed": len(chunk_timestamps),
                        "chunk_processing_times": chunk_processing_times,
                        "avg_chunk_processing_time": avg_chunk_processing_time,
                        "connection_time": ttfb if ttfb else 0,  # Separate connection time
                        "rtf": rtf,
                        "audio_duration": audio_duration
                    }
            except FileNotFoundError:
                logging.error(f"[Client {client_id}] Audio file not found at {audio_path}")
                return {"client_id": client_id, "status": "error", "message": "Audio file not found"}
            except Exception as e:
                logging.error(f"[Client {client_id}] Error during streaming: {e}")
                return {"client_id": client_id, "status": "error", "message": str(e)}

    except websockets.exceptions.ConnectionClosed as e:
        logging.error(f"[Client {client_id}] Connection closed unexpectedly: {e}")
        return {"client_id": client_id, "status": "error", "message": f"Connection closed: {e}"}
    except Exception as e:
        logging.error(f"[Client {client_id}] Could not connect to WebSocket: {e}")
        return {"client_id": client_id, "status": "error", "message": f"Connection failed: {e}"}

async def main(args):
    """Runs multiple WebSocket clients concurrently."""
    
    # Log the test configuration
    logging.info("\n" + "="*20 + " Test Configuration " + "="*20)
    logging.info(f"Target URI: {args.uri}")
    logging.info(f"Number of concurrent clients: {args.num_clients}")
    logging.info(f"Audio file: {args.audio_path}")
    logging.info(f"Client send chunk size: {args.chunk_size} bytes")
    logging.info(f"Server processing chunk size: {args.server_chunk_frames} frames")
    logging.info("-" * 40)

    start_time = time.time()
    
    tasks = [run_client(i, args.uri, args.audio_path, args.chunk_size, args.server_chunk_frames, args.timeout, args.inactivity_timeout, args.audio_duration) for i in range(args.num_clients)]
    results = await asyncio.gather(*tasks)
    
    end_time = time.time()
    total_duration = end_time - start_time
    
    logging.info("\n" + "="*20 + " Load Test Summary " + "="*20)
    logging.info(f"Total clients: {args.num_clients}")
    logging.info(f"Total execution time: {total_duration:.2f}s")
    logging.info(f"Inactivity timeout: {args.inactivity_timeout}s")
    
    successful_results = [r for r in results if r and r['status'] == 'success']
    success_count = len(successful_results)
    error_count = len(results) - success_count
    
    logging.info(f"Successful clients: {success_count}")
    logging.info(f"Failed clients: {error_count}")
    
    if success_count > 0:
        avg_time = sum(r['total_time'] for r in successful_results) / success_count
        logging.info(f"Average client duration: {avg_time:.2f}s")

        # Calculate and log TTFB
        valid_ttfb_results = [r['ttfb'] for r in successful_results if r.get('ttfb') is not None]
        if valid_ttfb_results:
            avg_ttfb = sum(valid_ttfb_results) / len(valid_ttfb_results)
            logging.info(f"Average Time to First Byte (TTFB): {avg_ttfb:.2f}s")

        # Calculate and log server processing time
        valid_server_time_results = [r['server_processing_time'] for r in successful_results if r.get('server_processing_time') is not None]
        if valid_server_time_results:
            avg_server_time = sum(valid_server_time_results) / len(valid_server_time_results)
            logging.info(f"Average server processing time: {avg_server_time:.2f}s")
            
        # Log from_finalize ack statistics
        from_finalize_acks = [r['received_from_finalize_ack'] for r in successful_results if r.get('received_from_finalize_ack') is not None]
        if from_finalize_acks:
            ack_count = sum(from_finalize_acks)
            logging.info(f"Received 'from_finalize' acks: {ack_count}/{len(from_finalize_acks)}")
            
        # Log chunk processing latency statistics
        valid_latency_results = [r['chunk_processing_latency'] for r in successful_results if r.get('chunk_processing_latency') is not None]
        if valid_latency_results:
            avg_latency = sum(valid_latency_results) / len(valid_latency_results)
            min_latency = min(valid_latency_results)
            max_latency = max(valid_latency_results)
            logging.info(f"Final chunk processing latency - Avg: {avg_latency:.3f}s, Min: {min_latency:.3f}s, Max: {max_latency:.3f}s")
            
        # Log total chunks processed
        total_chunks = sum(r.get('total_chunks_processed', 0) for r in successful_results)
        if total_chunks > 0:
            logging.info(f"Total chunks processed across all clients: {total_chunks}")
            
        # Log connection time statistics
        valid_connection_times = [r['connection_time'] for r in successful_results if r.get('connection_time', 0) > 0]
        if valid_connection_times:
            avg_connection_time = sum(valid_connection_times) / len(valid_connection_times)
            min_connection_time = min(valid_connection_times)
            max_connection_time = max(valid_connection_times)
            logging.info(f"Connection time (TTFB) - Avg: {avg_connection_time:.3f}s, Min: {min_connection_time:.3f}s, Max: {max_connection_time:.3f}s")
        
        # Log chunk processing time statistics (excluding connection time)
        valid_chunk_times = [r['avg_chunk_processing_time'] for r in successful_results if r.get('avg_chunk_processing_time', 0) > 0.001]
        if valid_chunk_times:
            avg_chunk_time = sum(valid_chunk_times) / len(valid_chunk_times)
            min_chunk_time = min(valid_chunk_times)
            max_chunk_time = max(valid_chunk_times)
            logging.info(f"Server processing time per chunk ({args.server_chunk_frames} frames) - Avg: {avg_chunk_time:.6f}s, Min: {min_chunk_time:.6f}s, Max: {max_chunk_time:.6f}s")
            
            # Calculate throughput based on server-side processing
            audio_duration_per_chunk = args.server_chunk_frames / DEFAULT_SAMPLE_RATE
            bytes_per_chunk = audio_duration_per_chunk * DEFAULT_SAMPLE_RATE * DEFAULT_SAMPLE_WIDTH
            
            bytes_per_second = bytes_per_chunk / avg_chunk_time
            logging.info(f"Processing throughput: {bytes_per_second:.1f} bytes/second ({bytes_per_second/1024:.1f} KB/s)")
            
            # Compare with client streaming rate
            client_streaming_rate = args.chunk_size / 0.1  # Based on 100ms interval
            logging.info(f"Client streaming rate: {client_streaming_rate:.1f} bytes/second ({client_streaming_rate/1024:.1f} KB/s)")
            
            if bytes_per_second >= client_streaming_rate:
                logging.info("✅ Server throughput is sufficient for the client's streaming rate.")
            else:
                logging.info("⚠️ Server throughput is slower than the client's streaming rate. Potential bottleneck.")
        else:
            logging.info("⚠️ No chunk processing time data available (too few chunks or no responses)")
            
        # Log individual chunk processing times for debugging
        for i, result in enumerate(successful_results):
            if result.get('chunk_processing_times'):
                chunk_times = result['chunk_processing_times']
                meaningful_times = [t for t in chunk_times if t > 0.001]
                zero_times = [t for t in chunk_times if t <= 0.001]
                
                logging.info(f"Client {result['client_id']} analysis (RTF: {result.get('rtf', 0):.2f}):")
                if result.get('avg_chunk_processing_time', 0) > 0:
                    logging.info(f"  - Avg Chunk Processing Time ({args.server_chunk_frames} frames): {result['avg_chunk_processing_time']:.6f}s")
                logging.info(f"  - Total chunks: {len(chunk_times)}")
                logging.info(f"  - Meaningful times (>1ms): {len(meaningful_times)}")
                logging.info(f"  - Zero/fast times (≤1ms): {len(zero_times)}")
                if meaningful_times:
                    logging.info(f"  - Meaningful processing times: {[f'{t:.6f}s' for t in meaningful_times]}")
                if zero_times:
                    logging.info(f"  - Fast processing times: {[f'{t:.6f}s' for t in zero_times[:5]]}...")  # Show first 5
            else:
                logging.info(f"Client {result['client_id']}: No chunk processing times recorded")

        # Log average RTF
        valid_rtfs = [r['rtf'] for r in successful_results if r.get('rtf', 0) > 0]
        if valid_rtfs:
            avg_rtf = sum(valid_rtfs) / len(valid_rtfs)
            avg_total_time = sum(r['total_time'] for r in successful_results) / len(successful_results)
            audio_duration = successful_results[0].get('audio_duration', 4.95)
            
            logging.info("\n" + "="*20 + " Real-Time Factor (RTF) Summary " + "="*20)
            logging.info(f"Audio Duration: {audio_duration}s")
            logging.info(f"Average Total Processing Time: {avg_total_time:.2f}s")
            logging.info(f"Average RTF: {avg_rtf:.2f} (Audio Duration / Total Time)")
            
            if avg_rtf >= 1.0:
                logging.info("✅ Server processing is faster than real-time (RTF >= 1.0)")
                logging.info(f"✅ Processing overhead: {((1/avg_rtf - 1) * 100):.1f}% slower than real-time")
            else:
                logging.info("⚠️ Server processing is slower than real-time (RTF < 1.0)")
                logging.info(f"⚠️ Processing overhead: {((1/avg_rtf - 1) * 100):.1f}% slower than real-time")
            
            # Performance recommendations
            if avg_rtf < 0.8:
                logging.info("🚨 CRITICAL: System is significantly slower than real-time. Consider:")
                logging.info("   - Reducing model complexity")
                logging.info("   - Using smaller chunk sizes")
                logging.info("   - Optimizing network latency")
            elif avg_rtf < 1.0:
                logging.info("⚠️ WARNING: System is slower than real-time. Consider:")
                logging.info("   - Optimizing model inference")
                logging.info("   - Reducing processing overhead")
            else:
                logging.info("✅ EXCELLENT: System is faster than real-time!")
                logging.info(f"✅ Real-time margin: {((avg_rtf - 1) * 100):.1f}% faster than real-time")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="WebSocket Streaming Load Tester")
    parser.add_argument("--uri", type=str, default=DEFAULT_URI, help="WebSocket server URI")
    parser.add_argument("--num-clients", type=int, default=DEFAULT_NUM_CLIENTS, help="Number of concurrent clients")
    parser.add_argument("--audio-path", type=str, default=DEFAULT_AUDIO_PATH, help="Path to the audio file to stream")
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE, help="Size of each audio chunk in bytes sent by the client.")
    parser.add_argument("--server-chunk-frames", type=int, default=1000, help="The server's internal chunk_size_frames for processing (e.g., 3828). This is CRITICAL for RTF calculation.")
    parser.add_argument("--timeout", type=int, default=30, help="Timeout in seconds for waiting for a response from the server.")
    parser.add_argument("--inactivity-timeout", type=int, default=60, help="Inactivity timeout in seconds (matches server parameter)")
    parser.add_argument("--audio-duration", type=float, default=4.95, help="The total duration of the audio file in seconds.")

    args = parser.parse_args()
    
    asyncio.run(main(args)) 