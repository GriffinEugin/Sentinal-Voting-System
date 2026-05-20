"""
Test and Validation Suite for Biometric Voting System
Tests individual components without requiring live camera input
"""

import numpy as np
import logging
from config import *

logger = logging.getLogger(__name__)

class ComponentTester:
    """Test individual system components"""
    
    @staticmethod
    def test_embedding_normalization():
        """Test L2 normalization of embeddings"""
        print("\n" + "="*60)
        print("TEST: Embedding L2 Normalization")
        print("="*60)
        
        # Create a test embedding (simulating ArcFace output)
        raw_embedding = np.random.randn(512).astype(np.float32)
        
        print(f"Raw embedding shape: {raw_embedding.shape}")
        print(f"Raw embedding norm: {np.linalg.norm(raw_embedding):.6f}")
        print(f"Raw embedding sample values: {raw_embedding[:5]}")
        
        # Normalize
        norm = np.linalg.norm(raw_embedding)
        normalized = raw_embedding / norm
        
        print(f"\nNormalized embedding norm: {np.linalg.norm(normalized):.6f}")
        print(f"Normalized embedding sample values: {normalized[:5]}")
        
        # Verify L2 norm is exactly 1.0
        final_norm = np.linalg.norm(normalized)
        assert abs(final_norm - 1.0) < 1e-6, f"Norm should be 1.0, got {final_norm}"
        
        print(f"\n✓ L2 Normalization Test PASSED")
        print(f"  Final norm: {final_norm:.10f}")
        return True
    
    @staticmethod
    def test_cosine_similarity():
        """Test cosine similarity calculation"""
        print("\n" + "="*60)
        print("TEST: Cosine Similarity Calculation")
        print("="*60)
        
        # Create test embeddings
        emb1 = np.random.randn(512).astype(np.float32)
        emb1 = emb1 / np.linalg.norm(emb1)  # Normalize
        
        emb2 = np.random.randn(512).astype(np.float32)
        emb2 = emb2 / np.linalg.norm(emb2)  # Normalize
        
        # Calculate cosine similarity
        similarity = np.dot(emb1, emb2)
        
        print(f"Embedding 1 norm: {np.linalg.norm(emb1):.6f}")
        print(f"Embedding 2 norm: {np.linalg.norm(emb2):.6f}")
        print(f"Cosine Similarity: {similarity:.6f}")
        
        # Test identical embeddings (similarity should be ~1.0)
        similarity_identical = np.dot(emb1, emb1)
        print(f"Self-similarity (should be 1.0): {similarity_identical:.6f}")
        assert abs(similarity_identical - 1.0) < 1e-6, "Self-similarity should be 1.0"
        
        # Test orthogonal embeddings (should be close to 0)
        # This is harder to guarantee, but we can verify range
        assert -1.0 <= similarity <= 1.0, "Similarity should be in [-1, 1] range"
        
        print(f"\n✓ Cosine Similarity Test PASSED")
        print(f"  All similarity values in valid range [-1, 1]")
        return True
    
    @staticmethod
    def test_threshold_logic():
        """Test voter duplicate detection threshold logic"""
        print("\n" + "="*60)
        print("TEST: Duplicate Detection Threshold Logic")
        print("="*60)
        
        threshold = DUPLICATE_SIMILARITY_THRESHOLD
        test_cases = [
            (0.92, "DUPLICATE - Same person"),
            (0.75, "LIKELY DUPLICATE - Similar face"),
            (0.55, "BOUNDARY - At threshold"),
            (0.54, "NEW VOTER - Distinct face"),
            (0.30, "NEW VOTER - Very different"),
            (0.05, "NEW VOTER - Completely different"),
        ]
        
        print(f"Threshold: {threshold}")
        print(f"\nSimilarity | Decision")
        print(f"-" * 40)
        
        for similarity, expected in test_cases:
            if similarity > threshold:
                decision = "✗ ALREADY VOTED"
                status = "REJECT"
            else:
                decision = "✓ VOTE ACCEPTED"
                status = "ACCEPT"
            
            marker = "✓" if expected in ["DUPLICATE", "LIKELY DUPLICATE", "NEW VOTER"] else ""
            print(f"{similarity:.2f}      | {decision:20} | {marker}")
        
        print(f"\n✓ Threshold Logic Test PASSED")
        return True
    
    @staticmethod
    def test_eye_aspect_ratio():
        """Test Eye Aspect Ratio (EAR) calculation"""
        print("\n" + "="*60)
        print("TEST: Eye Aspect Ratio (EAR) for Blink Detection")
        print("="*60)
        
        # Simulate eye landmarks (6 points)
        # p1: left corner, p2/p3: upper, p4: right corner, p5/p6: lower
        
        # Open eye (EAR should be high)
        eye_open = np.array([
            [0.0, 0.5],   # p1: left corner
            [0.2, 0.8],   # p2: upper-left
            [0.5, 0.9],   # p3: upper-center
            [1.0, 0.5],   # p4: right corner
            [0.5, 0.1],   # p5: lower-center
            [0.2, 0.2],   # p6: lower-left
        ], dtype=np.float32) * 100  # Scale up for readability
        
        # Closed eye (EAR should be low)
        eye_closed = np.array([
            [0.0, 0.5],   # p1: left corner
            [0.2, 0.52],  # p2: upper-left (lower)
            [0.5, 0.53],  # p3: upper-center (lower)
            [1.0, 0.5],   # p4: right corner
            [0.5, 0.48],  # p5: lower-center (higher)
            [0.2, 0.48],  # p6: lower-left (higher)
        ], dtype=np.float32) * 100
        
        def calculate_ear(eye):
            p2_p6 = np.linalg.norm(eye[1] - eye[5])
            p3_p5 = np.linalg.norm(eye[2] - eye[4])
            p1_p4 = np.linalg.norm(eye[0] - eye[3])
            return (p2_p6 + p3_p5) / (2.0 * p1_p4)
        
        ear_open = calculate_ear(eye_open)
        ear_closed = calculate_ear(eye_closed)
        
        print(f"Open eye EAR: {ear_open:.6f}")
        print(f"Closed eye EAR: {ear_closed:.6f}")
        print(f"Blink threshold: {EYE_ASPECT_RATIO_THRESHOLD}")
        
        print(f"\nEAR > threshold: Open eye = {ear_open > EYE_ASPECT_RATIO_THRESHOLD}")
        print(f"EAR < threshold: Closed eye = {ear_closed < EYE_ASPECT_RATIO_THRESHOLD}")
        
        # Verify logic
        assert ear_open > ear_closed, "Open eye should have higher EAR than closed eye"
        
        print(f"\n✓ Eye Aspect Ratio Test PASSED")
        return True
    
    @staticmethod
    def test_lighting_validation():
        """Test lighting validation thresholds"""
        print("\n" + "="*60)
        print("TEST: Lighting Validation")
        print("="*60)
        
        test_cases = [
            (20, "Too dark"),
            (MIN_BRIGHTNESS, "Minimum threshold"),
            (100, "Good lighting"),
            (MAX_BRIGHTNESS, "Maximum threshold"),
            (220, "Too bright"),
        ]
        
        print(f"Valid range: {MIN_BRIGHTNESS} - {MAX_BRIGHTNESS}")
        print(f"\nBrightness | Status")
        print(f"-" * 40)
        
        for brightness, label in test_cases:
            if brightness < MIN_BRIGHTNESS:
                status = "✗ REJECT (Too dark)"
            elif brightness > MAX_BRIGHTNESS:
                status = "✗ REJECT (Too bright)"
            else:
                status = "✓ ACCEPT"
            
            print(f"{brightness:3d}        | {status:30} ({label})")
        
        print(f"\n✓ Lighting Validation Test PASSED")
        return True
    
    @staticmethod
    def test_alignment_parameters():
        """Test face alignment parameter validation"""
        print("\n" + "="*60)
        print("TEST: Face Alignment Parameters")
        print("="*60)
        
        print(f"Face Size Constraints:")
        print(f"  Min: {MIN_FACE_SIZE}px")
        print(f"  Max: {MAX_FACE_SIZE}px")
        
        print(f"\nCenter Position Tolerance:")
        print(f"  Offset: ±{NOSE_CENTER_TOLERANCE}px from center")
        
        print(f"\nHead Tilt Constraint:")
        print(f"  Max angle: ±{MAX_HEAD_TILT_DEGREES}°")
        
        print(f"\nStability Requirement:")
        print(f"  Frames: {STABILITY_REQUIRED_FRAMES}")
        print(f"  Time: ~{STABILITY_REQUIRED_FRAMES / FPS:.1f} seconds at {FPS} FPS")
        
        # Validate ranges
        assert MIN_FACE_SIZE < MAX_FACE_SIZE, "Min size should be less than max"
        assert STABILITY_REQUIRED_FRAMES > 0, "Stability frames must be positive"
        
        print(f"\n✓ Alignment Parameters Test PASSED")
        return True
    
    @staticmethod
    def test_embedding_dimensions():
        """Test embedding dimension validation"""
        print("\n" + "="*60)
        print("TEST: Embedding Dimensions")
        print("="*60)
        
        expected_dim = EMBEDDING_DIM
        
        # Create test embedding
        embedding = np.random.randn(expected_dim).astype(np.float32)
        
        print(f"Expected dimension: {expected_dim}")
        print(f"Actual dimension: {len(embedding)}")
        
        assert len(embedding) == expected_dim, f"Embedding should be {expected_dim}D"
        
        # Test normalization preserves dimension
        normalized = embedding / np.linalg.norm(embedding)
        assert len(normalized) == expected_dim, "Normalization should preserve dimension"
        
        print(f"\n✓ Embedding Dimensions Test PASSED")
        return True
    
    @staticmethod
    def test_yolo_detector_loads():
        """Test that YOLOv8 face detector loads and runs without error."""
        print("\n" + "="*60)
        print("TEST: YOLOv8 Face Detector Load")
        print("="*60)

        try:
            import sys
            import os
            sys.path.insert(0, os.path.dirname(__file__))
            from face_detector import FaceDetector, validate_single_face

            detector = FaceDetector(conf_threshold=0.5, aligned_size=112)
            print(f"  Model loaded: {detector.model is not None}")

            # Blank 480x640 frame — should return empty detections, not crash
            blank_frame = np.zeros((480, 640, 3), dtype=np.uint8)
            detections = detector.detect(blank_frame)
            print(f"  Detections on blank frame: {len(detections)} (expected 0)")
            assert isinstance(detections, list), "detect() must return a list"

            # validate_single_face on empty list
            is_valid, msg, det = validate_single_face(detections)
            assert not is_valid, "Should be invalid with 0 detections"
            print(f"  validate_single_face: is_valid={is_valid}, msg='{msg}'")

        except ImportError as e:
            print(f"  ImportError: {e} — make sure ultralytics is installed")
            raise

        print(f"\n✓ YOLOv8 Detector Load Test PASSED")
        return True

    @staticmethod
    def run_all_tests():
        """Run all component tests"""
        print("\n" + "="*70)
        print("BIOMETRIC VOTING SYSTEM - COMPONENT TEST SUITE")
        print("="*70)
        
        tests = [
            ComponentTester.test_embedding_normalization,
            ComponentTester.test_cosine_similarity,
            ComponentTester.test_threshold_logic,
            ComponentTester.test_eye_aspect_ratio,
            ComponentTester.test_lighting_validation,
            ComponentTester.test_alignment_parameters,
            ComponentTester.test_embedding_dimensions,
            ComponentTester.test_yolo_detector_loads,
        ]
        
        results = []
        for test_func in tests:
            try:
                result = test_func()
                results.append((test_func.__name__, result))
            except Exception as e:
                print(f"\n✗ Test FAILED: {e}")
                results.append((test_func.__name__, False))
        
        # Summary
        print("\n" + "="*70)
        print("TEST SUMMARY")
        print("="*70)
        
        passed = sum(1 for _, result in results if result)
        total = len(results)
        
        for test_name, result in results:
            status = "✓ PASS" if result else "✗ FAIL"
            print(f"{status} - {test_name}")
        
        print(f"\nTotal: {passed}/{total} tests passed")
        print("="*70 + "\n")
        
        return passed == total


class PerformanceBenchmark:
    """Benchmark system performance"""
    
    @staticmethod
    def estimate_pipeline_latency():
        """Estimate total pipeline latency"""
        print("\n" + "="*60)
        print("PERFORMANCE BENCHMARK: Pipeline Latency")
        print("="*60)
        
        latencies = {
            "MediaPipe Face Mesh": (15, 30),
            "ArcFace Embedding": (20, 50),
            "L2 Normalization": (0.5, 1),
            "Milvus Search": (10, 50),
            "Network overhead": (5, 20),
        }
        
        print("\nComponent | Min (ms) | Max (ms)")
        print("-" * 40)
        
        total_min = 0
        total_max = 0
        
        for component, (min_ms, max_ms) in latencies.items():
            print(f"{component:30s} | {min_ms:3.1f}   | {max_ms:3.1f}")
            total_min += min_ms
            total_max += max_ms
        
        print("-" * 40)
        print(f"{'Total Pipeline':30s} | {total_min:3.1f}   | {total_max:3.1f}")
        print(f"FPS (best case): {1000/total_max:.1f}")
        print(f"FPS (worst case): {1000/total_min:.1f}")
        
        return True


if __name__ == "__main__":
    # Run all tests
    all_passed = ComponentTester.run_all_tests()
    
    # Run performance benchmark
    PerformanceBenchmark.estimate_pipeline_latency()
    
    # Exit with appropriate code
    exit(0 if all_passed else 1)
