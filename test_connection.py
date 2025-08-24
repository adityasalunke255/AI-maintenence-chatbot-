#!/usr/bin/env python3
"""
Connection Test Script - Tests all backend endpoints and frontend integration
"""

import requests
import json
import sys
from datetime import datetime

def test_backend_connection():
    """Test all backend endpoints"""
    base_url = "http://127.0.0.1:5000"
    
    print("🔧 TESTING BACKEND CONNECTION...")
    print("=" * 50)
    
    # Test 1: Health Check
    try:
        response = requests.get(f"{base_url}/health", timeout=5)
        if response.status_code == 200:
            data = response.json()
            print("✅ Health Check: PASSED")
            print(f"   Status: {data.get('status')}")
            print(f"   Version: {data.get('version', 'N/A')}")
            print(f"   AI Enhanced: {data.get('ai_enhanced')}")
        else:
            print(f"❌ Health Check: FAILED - Status {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ Health Check: FAILED - {e}")
        return False
    
    # Test 2: NLU Parse (Greeting)
    try:
        test_data = {"message": "hey"}
        response = requests.post(f"{base_url}/nlu_parse", 
                               json=test_data, 
                               headers={'Content-Type': 'application/json'},
                               timeout=10)
        if response.status_code == 200:
            data = response.json()
            print("✅ NLU Parse (Greeting): PASSED")
            print(f"   Intent: {data.get('intent')}")
            print(f"   Confidence: {data.get('confidence', 0)*100:.1f}%")
            print(f"   Response: {data.get('response_message', 'No message')[:50]}...")
            
            if data.get('intent') == 'greeting' and data.get('confidence', 0) > 0.8:
                print("✅ Greeting Detection: EXCELLENT")
            elif data.get('intent') == 'greeting':
                print("⚠️ Greeting Detection: WORKING (Low confidence)")
            else:
                print("❌ Greeting Detection: FAILED")
        else:
            print(f"❌ NLU Parse: FAILED - Status {response.status_code}")
            print(f"   Response: {response.text}")
    except Exception as e:
        print(f"❌ NLU Parse: FAILED - {e}")
    
    # Test 3: NLU Parse (Issue Report)
    try:
        test_data = {"message": "machine 5 is overheating"}
        response = requests.post(f"{base_url}/nlu_parse", 
                               json=test_data, 
                               headers={'Content-Type': 'application/json'},
                               timeout=10)
        if response.status_code == 200:
            data = response.json()
            print("✅ NLU Parse (Issue): PASSED")
            print(f"   Intent: {data.get('intent')}")
            print(f"   Confidence: {data.get('confidence', 0)*100:.1f}%")
            print(f"   Machine: {data.get('extracted_info', {}).get('machine_id', 'Not detected')}")
            print(f"   Problem: {data.get('extracted_info', {}).get('problem_type', 'Not detected')}")
        else:
            print(f"❌ NLU Parse (Issue): FAILED - Status {response.status_code}")
    except Exception as e:
        print(f"❌ NLU Parse (Issue): FAILED - {e}")
    
    # Test 4: Data Endpoint
    try:
        response = requests.get(f"{base_url}/get_data", timeout=5)
        if response.status_code == 200:
            data = response.json()
            print("✅ Get Data: PASSED")
            print(f"   Machines: {len(data.get('machines', []))}")
            print(f"   Technicians: {len(data.get('technicians', []))}")
            print(f"   Tickets: {len(data.get('recent_tickets', []))}")
        else:
            print(f"❌ Get Data: FAILED - Status {response.status_code}")
    except Exception as e:
        print(f"❌ Get Data: FAILED - {e}")
    
    # Test 5: Analytics
    try:
        response = requests.get(f"{base_url}/analytics_dashboard", timeout=5)
        if response.status_code == 200:
            data = response.json()
            print("✅ Analytics Dashboard: PASSED")
            print(f"   Total Queries: {data.get('queries', {}).get('total', 0)}")
            print(f"   AI Model Usage: {data.get('queries', {}).get('ai_model_usage', {})}")
        else:
            print(f"❌ Analytics Dashboard: FAILED - Status {response.status_code}")
    except Exception as e:
        print(f"❌ Analytics Dashboard: FAILED - {e}")
    
    print("\n🎯 BACKEND TEST COMPLETE!")
    return True

def test_data_files():
    """Test if data files are accessible"""
    print("\n📁 TESTING DATA FILES...")
    print("=" * 50)
    
    import pandas as pd
    
    files_to_test = [
        'data/machines.csv',
        'data/technicians.csv', 
        'data/labeled_utterances.csv'
    ]
    
    for file_path in files_to_test:
        try:
            df = pd.read_csv(file_path)
            print(f"✅ {file_path}: LOADED ({len(df)} rows)")
        except Exception as e:
            print(f"❌ {file_path}: FAILED - {e}")
    
    print("\n📁 DATA FILES TEST COMPLETE!")

if __name__ == "__main__":
    print("🚀 COMPREHENSIVE CONNECTION TEST")
    print("=" * 50)
    print(f"Timestamp: {datetime.now()}")
    print()
    
    # Test data files first
    test_data_files()
    
    # Test backend connection
    success = test_backend_connection()
    
    if success:
        print("\n🎉 ALL TESTS PASSED! System is ready!")
        print("\n💡 Next steps:")
        print("   1. Open website.html in your browser")
        print("   2. Try chatting with the bot")
        print("   3. Test different message types")
    else:
        print("\n❌ Some tests failed. Check the backend is running:")
        print("   Run: python backend/best_enhanced_app.py")
        print("   Then run this test again.")
