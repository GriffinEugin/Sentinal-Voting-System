# Biometric Voting System Dependency Fix TODO

## Approved Plan Steps (Quick Review Strategy - No Ninja, Wheels Only)

**Status: Steps 1-2 Complete. NumPy 1.26.4 source build running (15.8MB downloaded). Awaiting completion before protobuf/opencv/mediapipe/deepface. Python 3.12.11 venv pip 25.0.1.**

### Step 1: Upgrade pip [PENDING]
- `python -m pip install --upgrade pip`
- Ensures best wheel resolution.

### Step 2: Clear pip cache [PENDING]  
- `pip cache purge`
- Removes corrupted cache.

### Step 3: Install packages individually with --prefer-binary --only-binary=:all: --no-build-isolation [PENDING]
Manual install order to avoid conflicts (NumPy first):
```
pip install numpy==1.24.3 --prefer-binary --only-binary=:all: --no-build-isolation
pip install protobuf --prefer-binary --only-binary=:all: --no-build-isolation  
pip install opencv-python==4.8.1.78 --prefer-binary --only-binary=:all: --no-build-isolation
pip install mediapipe==0.10.8 --prefer-binary --only-binary=:all: --no-build-isolation
pip install deepface --prefer-binary --only-binary=:all: --no-build-isolation
```

### Step 4: Install remaining requirements [PENDING]
```
pip install -r requirements.txt --prefer-binary --only-binary=:all: --no-build-isolation
```

### Step 5: Verify installation [PENDING]
- `pip list | findstr "numpy opencv mediapipe"`
- `python -c "import numpy, cv2, mediapipe; print('All good!')"`

### Step 6: Test system [PENDING]
- `python test_components.py`
- `python biometric_voting_system.py`

**Notes:**
- Python 3.12 compatibility issues with NumPy 2.x → stick to pinned 1.24.3
- No Ninja/Visual Studio (time-critical for review)
- `--only-binary=:all:` fails if no wheel (safety net)
- User is 3rd-year AI/Data Science student, time-constrained

**Progress Tracking:** Update this file after each completed step.

