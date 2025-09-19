#!/usr/bin/env python3
"""
Simple test script to verify USB camera MJPEG streaming
"""
import requests
import time

def test_web_interface():
    """Test the web interface login and camera control"""
    session = requests.Session()
    
    # Login
    login_data = {'password': 'walle'}
    response = session.post('http://localhost:5000/login_request', data=login_data)
    print(f"Login response status: {response.status_code}")
    
    # Start camera
    camera_data = {'type': 'streamer', 'value': 'on'}
    response = session.post('http://localhost:5000/settings', data=camera_data)
    print(f"Camera start response: {response.status_code}")
    print(f"Response content: {response.text}")
    
    # Wait a bit for camera to start
    time.sleep(3)
    
    # Test MJPEG stream
    try:
        stream_response = requests.get('http://localhost:8080/stream.mjpg', stream=True, timeout=5)
        print(f"Stream response status: {stream_response.status_code}")
        print(f"Stream headers: {dict(stream_response.headers)}")
        
        # Read first few bytes
        chunk = next(stream_response.iter_content(chunk_size=1024))
        print(f"First chunk length: {len(chunk)}")
        print(f"First chunk preview: {chunk[:100]}")
        
    except Exception as e:
        print(f"Stream test error: {e}")

if __name__ == "__main__":
    test_web_interface()