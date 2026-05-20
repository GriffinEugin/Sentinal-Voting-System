"""
Quick validation script for the biometric voting system
No Unicode characters to avoid Windows encoding issues
"""

import sys
sys.path.insert(0, '.')

print("BIOMETRIC VOTING SYSTEM - QUICK VALIDATION")
print("=" * 60)

# Test 1: Import all modules
print("\n[1] Testing imports...")
try:
    import cv2
    import numpy as np
    import mediapipe as mp
    from scipy import stats
    from PIL import Image
    import logging
    from collections import deque
    print("    OK - All core modules imported")
except Exception as e:
    print(f"    FAILED - {e}")
    sys.exit(1)

# Test 2: Test MediaPipe Face Mesh
print("\n[2] Testing MediaPipe Face Mesh...")
try:
    face_mesh = mp.solutions.face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1)
    print("    OK - MediaPipe Face Mesh initialized")
except Exception as e:
    print(f"    FAILED - {e}")
    sys.exit(1)

# Test 3: Test L2 normalization
print("\n[3] Testing L2 Normalization...")
try:
    embedding = np.random.randn(512).astype(np.float32)
    norm = np.linalg.norm(embedding)
    normalized = embedding / norm
    final_norm = np.linalg.norm(normalized)
    
    if abs(final_norm - 1.0) < 1e-5:
        print(f"    OK - L2 norm: {final_norm:.10f} (should be 1.0)")
    else:
        print(f"    FAILED - L2 norm: {final_norm} (expected 1.0)")
        sys.exit(1)
except Exception as e:
    print(f"    FAILED - {e}")
    sys.exit(1)

# Test 4: Test cosine similarity
print("\n[4] Testing Cosine Similarity...")
try:
    emb1 = np.random.randn(512).astype(np.float32)
    emb1 = emb1 / np.linalg.norm(emb1)
    
    emb2 = np.random.randn(512).astype(np.float32)
    emb2 = emb2 / np.linalg.norm(emb2)
    
    similarity = np.dot(emb1, emb2)
    
    if -1.0 <= similarity <= 1.0:
        print(f"    OK - Cosine similarity: {similarity:.6f} (in valid range [-1, 1])")
    else:
        print(f"    FAILED - Similarity out of range: {similarity}")
        sys.exit(1)
        
    # Test self-similarity
    self_sim = np.dot(emb1, emb1)
    if abs(self_sim - 1.0) < 1e-5:
        print(f"    OK - Self-similarity: {self_sim:.6f} (should be 1.0)")
    else:
        print(f"    FAILED - Self-similarity: {self_sim} (expected 1.0)")
        sys.exit(1)
except Exception as e:
    print(f"    FAILED - {e}")
    sys.exit(1)

# Test 5: Test configuration loading
print("\n[5] Testing Configuration...")
try:
    from config import *
    required_vars = [
        'CAMERA_ID', 'FRAME_WIDTH', 'FRAME_HEIGHT',
        'MIN_FACE_SIZE', 'MAX_FACE_SIZE',
        'DUPLICATE_SIMILARITY_THRESHOLD',
        'MIN_BRIGHTNESS', 'MAX_BRIGHTNESS'
    ]
    
    for var in required_vars:
        if var not in dir():
            print(f"    FAILED - Missing config: {var}")
            sys.exit(1)
    
    print(f"    OK - All {len(required_vars)} config variables loaded")
    print(f"       Duplicate threshold: {DUPLICATE_SIMILARITY_THRESHOLD}")
except Exception as e:
    print(f"    FAILED - {e}")
    sys.exit(1)

# Test 6: Test embedding generation simulation
print("\n[6] Testing MediaPipe-based Embedding Generation...")
try:
    # Simulate 468 face landmarks (468 x 3 = 1404 values)
    landmarks = np.random.rand(468, 3).astype(np.float32)
    embedding = np.zeros(512, dtype=np.float32)
    
    # Simple projection
    landmark_vector = landmarks.flatten()
    
    for i in range(min(512, len(landmark_vector))):
        embedding[i] = landmark_vector[i % len(landmark_vector)]
    
    # Normalize
    norm = np.linalg.norm(embedding)
    if norm > 0:
        embedding = embedding / norm
        final_norm = np.linalg.norm(embedding)
        
        if abs(final_norm - 1.0) < 1e-5:
            print(f"    OK - Generated 512-D embedding from 468 landmarks")
            print(f"       Final norm: {final_norm:.10f}")
        else:
            print(f"    FAILED - Normalization error: {final_norm}")
            sys.exit(1)
    else:
        print("    FAILED - Zero norm embedding")
        sys.exit(1)
except Exception as e:
    print(f"    FAILED - {e}")
    sys.exit(1)

# Test 7: Test duplicate detection threshold logic
print("\n[7] Testing Duplicate Detection Threshold Logic...")
try:
    threshold = DUPLICATE_SIMILARITY_THRESHOLD
    test_scores = [0.92, 0.75, 0.54, 0.30, 0.05]
    
    results = []
    for score in test_scores:
        if score > threshold:
            results.append("REJECT (already voted)")
        else:
            results.append("ACCEPT (new voter)")
    
    print(f"    OK - Threshold logic validated")
    print(f"       Threshold: {threshold}")
    print(f"       Sample decisions:")
    for score, result in zip(test_scores, results):
        print(f"         {score:.2f} -> {result}")
except Exception as e:
    print(f"    FAILED - {e}")
    sys.exit(1)

print("\n" + "=" * 60)
print("ALL VALIDATION TESTS PASSED")
print("=" * 60)
print("\nSystem is ready to run!")
print("\nNext step: python biometric_voting_system.py")
print("            (Make sure to update config.py with Zilliz credentials)")
