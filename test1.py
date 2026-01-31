#!/usr/bin/env python3
"""
Automated test for News MCP Server
This script starts the server and tests it automatically
"""

import json
import subprocess
import sys
import time
from threading import Thread

def read_output(process):
    """Read and print server output"""
    while True:
        line = process.stdout.readline()
        if not line:
            break
        try:
            response = json.loads(line)
            print("✅ Response received:")
            print(json.dumps(response, indent=2))
            print("\n" + "="*60 + "\n")
        except json.JSONDecodeError:
            print(f"Raw output: {line.strip()}")

def send_request(process, request, description):
    """Send a request to the server"""
    print(f"\n📤 {description}")
    print(f"Request: {request['method']}")
    print(json.dumps(request, indent=2))
    print("\n⏳ Waiting for response...\n")
    
    process.stdin.write(json.dumps(request) + "\n")
    process.stdin.flush()
    time.sleep(2)  # Wait for response

def main():
    print("="*60)
    print("🚀 Starting News MCP Server Test")
    print("="*60)
    
    # Start the server
    print("\n1. Starting mcp_server.py...")
    process = subprocess.Popen(
        [sys.executable, "mcp_server.py"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1
    )
    
    # Start output reader thread
    output_thread = Thread(target=read_output, args=(process,), daemon=True)
    output_thread.start()
    
    # Wait for server to start
    print("⏳ Waiting for server to start...")
    time.sleep(2)
    
    try:
        # Test 1: Initialize
        send_request(process, {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {}
        }, "TEST 1: Initialize Server")
        
        # Test 2: List tools
        send_request(process, {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/list",
            "params": {}
        }, "TEST 2: List Available Tools")
        
        # Test 3: Get headlines
        send_request(process, {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "get_top_headlines",
                "arguments": {
                    "country": "us",
                    "category": "technology",
                    "page_size": 3
                }
            }
        }, "TEST 3: Get Top Headlines (US Technology)")
        
        # Test 4: Search news
        send_request(process, {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "search_news",
                "arguments": {
                    "query": "AI",
                    "page_size": 2
                }
            }
        }, "TEST 4: Search News (AI)")
        
        print("\n✅ All tests sent successfully!")
        print("Check the output above for results.")
        print("\nPress Ctrl+C to stop the server...")
        
        # Keep running
        process.wait()
        
    except KeyboardInterrupt:
        print("\n\n🛑 Stopping server...")
        process.terminate()
        process.wait()
        print("✅ Server stopped.")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        process.terminate()
        process.wait()
        sys.exit(1)

if __name__ == "__main__":
    main()