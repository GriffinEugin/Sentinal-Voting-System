"""
Quick Start Guide for Biometric Voting System
Run this script to guide you through initial setup
"""

import os
import sys
import subprocess
from pathlib import Path

def print_section(title):
    """Print formatted section header"""
    print("\n" + "="*70)
    print(f"  {title}")
    print("="*70)

def print_step(step_num, title, description=""):
    """Print formatted step"""
    print(f"\n[STEP {step_num}] {title}")
    if description:
        print(f"  {description}")

def check_python_version():
    """Check if Python version meets requirements"""
    print_step(1, "Checking Python Version", "Requires Python 3.8+")
    
    major, minor = sys.version_info[:2]
    version_str = f"{major}.{minor}"
    
    print(f"  Detected: Python {version_str}")
    
    if major < 3 or (major == 3 and minor < 8):
        print("  ✗ ERROR: Python 3.8+ required!")
        return False
    
    print("  ✓ Python version OK")
    return True

def check_pip():
    """Check if pip is available"""
    print_step(2, "Checking pip Installation")
    
    try:
        result = subprocess.run(["pip", "--version"], capture_output=True, text=True)
        if result.returncode == 0:
            print(f"  {result.stdout.strip()}")
            print("  ✓ pip available")
            return True
    except:
        pass
    
    print("  ✗ pip not found")
    return False

def check_venv():
    """Check if venv exists and is activated"""
    print_step(3, "Checking Virtual Environment")
    
    in_venv = hasattr(sys, 'real_prefix') or (
        hasattr(sys, 'base_prefix') and sys.base_prefix != sys.prefix
    )
    
    if in_venv:
        print(f"  Virtual environment: {sys.prefix}")
        print("  ✓ Virtual environment activated")
        return True
    else:
        print("  ⚠ No virtual environment detected")
        print("  Recommendation: Create one with:")
        print("    python -m venv venv")
        print("    .\\venv\\Scripts\\activate  (Windows)")
        print("    source venv/bin/activate  (macOS/Linux)")
        return False

def install_dependencies():
    """Install required packages from requirements.txt"""
    print_step(4, "Installing Dependencies", "Installing from requirements.txt")
    
    req_file = Path("requirements.txt")
    if not req_file.exists():
        print("  ✗ requirements.txt not found!")
        return False
    
    print("  Installing packages...")
    try:
        result = subprocess.run(
            [sys.executable, "-m", "pip", "install", "-r", "requirements.txt"],
            capture_output=True,
            text=True
        )
        
        if result.returncode == 0:
            print("  ✓ Dependencies installed successfully")
            return True
        else:
            print(f"  ✗ Installation failed:\n{result.stderr}")
            return False
    except Exception as e:
        print(f"  ✗ Error: {e}")
        return False

def check_camera():
    """Check if camera is available"""
    print_step(5, "Checking Camera", "Testing OpenCV camera access")
    
    try:
        import cv2
        cap = cv2.VideoCapture(0)
        
        if cap.isOpened():
            print("  ✓ Camera detected and accessible")
            cap.release()
            return True
        else:
            print("  ⚠ Camera not accessible")
            print("  Ensure camera permissions are granted")
            return False
    except Exception as e:
        print(f"  ✗ Error accessing camera: {e}")
        return False

def check_mediapipe():
    """Check if MediaPipe is installed"""
    print_step(6, "Checking MediaPipe", "Required for face detection")
    
    try:
        import mediapipe
        print(f"  MediaPipe version: {mediapipe.__version__}")
        print("  ✓ MediaPipe available")
        return True
    except ImportError:
        print("  ✗ MediaPipe not installed")
        return False

def check_insightface():
    """Check if InsightFace is installed"""
    print_step(7, "Checking InsightFace", "Required for ArcFace embeddings")
    
    try:
        import insightface
        print(f"  InsightFace available")
        print("  ✓ InsightFace installed")
        return True
    except ImportError:
        print("  ✗ InsightFace not installed")
        return False

def check_pymilvus():
    """Check if PyMilvus is installed"""
    print_step(8, "Checking PyMilvus", "Required for vector database")
    
    try:
        import pymilvus
        print(f"  PyMilvus version: {pymilvus.__version__}")
        print("  ✓ PyMilvus available")
        return True
    except ImportError:
        print("  ✗ PyMilvus not installed")
        return False

def check_config():
    """Check if config is set up"""
    print_step(9, "Checking Configuration", "Verifying Zilliz credentials")
    
    try:
        from config import MILVUS_URI, MILVUS_TOKEN
        
        if MILVUS_URI == "YOUR_ZILLIZ_URI" or MILVUS_TOKEN == "YOUR_API_KEY":
            print("  ⚠ Zilliz credentials not configured")
            print("  Action required:")
            print("    1. Create account at https://cloud.zilliz.com/")
            print("    2. Copy URI and API key from Connection Info")
            print("    3. Update config.py with your credentials")
            print("    4. Set MILVUS_URI and MILVUS_TOKEN")
            return False
        
        # Don't print actual credentials for security
        print("  ✓ Zilliz credentials configured")
        return True
    
    except Exception as e:
        print(f"  ✗ Error reading config: {e}")
        return False

def suggest_next_steps():
    """Suggest next steps based on setup results"""
    print_section("NEXT STEPS")
    
    print("""
1. CONFIGURE ZILLIZ CLOUD:
   - Visit: https://cloud.zilliz.com/
   - Create a free account
   - Create a new cluster
   - Get URI and API key from Connection Info
   - Edit config.py and update MILVUS_URI and MILVUS_TOKEN

2. RUN COMPONENT TESTS:
   python test_components.py
   This validates all system components without camera

3. RUN SYSTEM:
   python biometric_voting_system.py
   
   The system will:
   - Display live camera feed
   - Show green oval guide for face positioning
   - Detect and validate face alignment
   - Check lighting and liveness
   - Capture embedding and verify voter
   - Display decision: "✓ VOTE ACCEPTED" or "✗ ALREADY VOTED"

4. SYSTEM CONTROLS:
   - Position face inside oval
   - Wait for all checks to pass (green ✓)
   - Hold still for ~1-2 seconds
   - System automatically captures and verifies
   - Press 'q' to quit

5. TROUBLESHOOTING:
   Check biometric_voting.log for detailed logs
   Review README.md for detailed documentation
""")

def main():
    """Run setup wizard"""
    print_section("BIOMETRIC VOTING AUTHENTICATION SYSTEM - SETUP WIZARD")
    
    print("""
This wizard will check your system configuration and guide you through
the setup process for the biometric voting system.

  Components:
  • MediaPipe Face Mesh (468 landmarks)
  • ArcFace (face embeddings)
  • Milvus/Zilliz Cloud (vector database)
  • OpenCV (camera & UI)
""")
    
    checks = [
        ("Python Version", check_python_version),
        ("pip Package Manager", check_pip),
        ("Virtual Environment", check_venv),
        ("Dependencies Installation", install_dependencies),
        ("Camera Access", check_camera),
        ("MediaPipe", check_mediapipe),
        ("InsightFace", check_insightface),
        ("PyMilvus", check_pymilvus),
        ("Configuration", check_config),
    ]
    
    results = {}
    for name, check_func in checks:
        try:
            result = check_func()
            results[name] = result
        except Exception as e:
            print(f"  ✗ Unexpected error: {e}")
            results[name] = False
    
    # Summary
    print_section("SETUP SUMMARY")
    
    critical = ["Python Version", "pip Package Manager", "Dependencies Installation"]
    warnings = ["Virtual Environment", "Camera Access", "Configuration"]
    
    all_critical_ok = all(results.get(c, False) for c in critical)
    all_good = all(results.values())
    
    print("\nStatus:")
    for name, result in results.items():
        status = "✓" if result else "✗"
        print(f"  {status} {name}")
    
    print("\n")
    
    if not all_critical_ok:
        print("✗ SETUP INCOMPLETE - Critical checks failed")
        print("Please fix the issues above before proceeding.")
        suggest_next_steps()
        return False
    
    if all_good:
        print("✓ SETUP COMPLETE - All checks passed!")
        print("Your system is ready for biometric voting.")
    else:
        print("⚠ SETUP PARTIAL - Some optional checks failed")
        print("Check warnings above and update configuration as needed.")
    
    suggest_next_steps()
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
