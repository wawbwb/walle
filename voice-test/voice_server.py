import asyncio
import websockets
import sounddevice as sd
import subprocess
import os
import struct

SAMPLERATE = 16000
CHANNELS = 1
CHUNK = 2048
TONE_FILE = "connected.wav"

clients = set()

def generate_connection_tone():
    if not os.path.exists(TONE_FILE):
        print("Generating connection tone...")
        subprocess.run([
            "espeak", "-s", "140", "-v", "en", "Connection successful", "-w", TONE_FILE
        ], check=True)
    else:
        print("Tone file already exists.")

async def send_tone_to_client(websocket):
    try:
        with open(TONE_FILE, "rb") as f:
            data = f.read()
        await websocket.send(data)
        print("Sent connection tone to client")
    except Exception as e:
        print("Error sending connection tone:", e)

async def send_audio(websocket):
    await send_tone_to_client(websocket)

  
    await websocket.send(struct.pack('!I', 0xFFFFFFFF))

    send_queue = asyncio.Queue()

    async def sender():
        while True:
            data = await send_queue.get()
            if data is None:
                break
            try:
                await websocket.send(data)
            except:
                break

    sender_task = asyncio.create_task(sender())

    def callback(indata, frames, time, status):
        if status:
            print("Input stream status:", status)
        try:
            send_queue.put_nowait(indata.tobytes())
        except:
            pass

    with sd.InputStream(samplerate=SAMPLERATE, channels=CHANNELS,
                        dtype='int16', callback=callback, blocksize=CHUNK):
        print("Microphone streaming started")
        try:
            await websocket.wait_closed()
        finally:
            await send_queue.put(None)
            await sender_task

async def handler(websocket):
    clients.add(websocket)
    print(f"Client connected: {websocket.remote_address}")
    try:
        await send_audio(websocket)
    except Exception as e:
        print("Connection error:", e)
    finally:
        clients.remove(websocket)
        print(f"Client disconnected: {websocket.remote_address}")

async def main():
    generate_connection_tone()
    async with websockets.serve(handler, "0.0.0.0", 8765):
        print("WebSocket server running at ws://0.0.0.0:8765")
        await asyncio.Future()  # Run forever

if __name__ == "__main__":
    asyncio.run(main())
