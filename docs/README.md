# Biometric Voting Authentication System

A production-grade Python system for secure voter authentication using facial biometrics, liveness detection, and vector similarity search.

## Features

✅ **Real-time Face Detection** - MediaPipe Face Mesh (468 landmarks)  
✅ **Face Alignment Validation** - Oval guide with centering, size, and tilt checks  
✅ **Liveness Detection** - Eye blink detection (EAR) + movement verification  
✅ **Lighting Validation** - Brightness checks (40-200 range)  
✅ **Face Embeddings** - ArcFace model (512-dim L2-normalized)  
✅ **Vector Database** - Milvus/Zilliz Cloud with cosine similarity  
✅ **Duplicate Detection** - Threshold-based voter verification (0.55 similarity)  
✅ **Production Logging** - Comprehensive debug and info logs  

## Architecture

```
Camera Input
    ↓
[MediaPipe Face Mesh] ← 468 landmarks
    ↓
Face Alignment Check ← Nose center, face size, head tilt
    ↓
Lighting Validation ← Brightness check (40-200)
    ↓
Liveness Detection ← Eye blink detection + movement
    ↓
[ArcFace Model] ← 512-dim embedding
    ↓
L2 Normalization (CRITICAL)
    ↓
[Milvus Vector DB] ← Top-1 nearest neighbor search
    ↓
Similarity Threshold Check (>0.55 = DUPLICATE)
    ↓
Decision: VOTE ACCEPTED / ALREADY VOTED
```

## System Requirements

- **Python**: 3.8+
- **GPU** (optional): CUDA 11.x for faster processing
- **Zilliz Cloud Account**: For vector database (free tier available)
- **Webcam**: 720p recommended

## Installation

### 1. Clone / Navigate to Project

```bash
cd "c:\Users\Lenovo\Desktop\my_pro"
```

### 2. Create Virtual Environment (Recommended)

```bash
# Windows PowerShell
python -m venv venv
.\venv\Scripts\Activate.ps1

# macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Download ArcFace Model

The first run will auto-download the model:

```bash
python -c "from insightface.app import FaceAnalysis; app = FaceAnalysis('buffalo_l'); app.prepare(ctx_id=0)"
```

## Configuration

### Update Zilliz Credentials

Edit `config.py` and set your credentials:

```python
MILVUS_URI = "https://xxx.zilliz.cloud:19530"
MILVUS_TOKEN = "user:password"
```

**How to Get Zilliz Credentials:**

1. Sign up at [Zilliz Cloud](https://cloud.zilliz.com/)
2. Create a new cluster
3. Navigate to **Connection Info** → Copy URI and API key
4. Paste into `config.py`

### Adjust Thresholds (Optional)

In `config.py`, you can fine-tune:

- **Face Size**: `MIN_FACE_SIZE`, `MAX_FACE_SIZE`
- **Alignment Tolerance**: `NOSE_CENTER_TOLERANCE`, `MAX_HEAD_TILT_DEGREES`
- **Stability Required**: `STABILITY_REQUIRED_FRAMES` (frames before capture)
- **Duplicate Threshold**: `DUPLICATE_SIMILARITY_THRESHOLD` (0.55 default)
- **Lighting Range**: `MIN_BRIGHTNESS`, `MAX_BRIGHTNESS`

## Running the System

```bash
python biometric_voting_system.py
```

### UI Controls

- **Oval Guide**: Green ellipse shows desired face position
- **Real-time Feedback**:
  - "Move closer" → Face too small
  - "Move back" → Face too large
  - "Center face" → Off-center
  - "Hold still" → Head tilted
  - "Blink required" → No recent blink detected

- **Status Indicators**:
  - ✓ Green = Valid
  - ✗ Red = Invalid
  - Yellow = In progress

- **Keystroke**: Press `q` to quit

## How It Works

### 1. **Alignment Check**
- Detects 468 face landmarks using MediaPipe
- Validates nose position within ±60px of center
- Checks face size (150-500 px)
- Measures head tilt (<15°)

### 2. **Liveness Detection**
- **Eye Blink Detection** (EAR method):
  - Calculates Eye Aspect Ratio from 12 eye landmarks
  - Triggers on EAR < 0.2 threshold
  - Requires minimum 1 blink in recent frames
  
- **Movement Check**:
  - Tracks nose landmark position
  - Rejects static frames (movement < 10px)

### 3. **Lighting Validation**
- Converts frame to grayscale
- Calculates mean brightness (0-255)
- Rejects if < 40 (too dark) or > 200 (too bright)

### 4. **Face Embedding Extraction**
- Uses ArcFace model (buffalo_l)
- Generates 512-dimensional embedding
- **Applies L2 normalization** (embedding / ||embedding||)
  - Critical for cosine similarity matching

### 5. **Duplicate Detection**
```python
similarity_score = search_nearest_embedding()

if similarity_score > 0.55:
    → "ALREADY VOTED" (Reject)
else:
    → "VOTE ACCEPTED" (Insert & Accept)
```

## Log Output

### Info Level
```
2026-03-24 12:34:50,123 - INFO - Initializing camera 0...
2026-03-24 12:34:50,456 - INFO - Camera initialized successfully
2026-03-24 12:34:51,789 - INFO - Successfully connected to Milvus
2026-03-24 12:34:52,012 - INFO - Face extracted successfully with ID: 12345
```

### Debug Level
```
2026-03-24 12:35:00,100 - DEBUG - Face size: 200x220, Offset: (5, 8), Rotation: 3.2°
2026-03-24 12:35:00,120 - DEBUG - EAR: 0.285, Blinks: 1, Feedback: 
2026-03-24 12:35:00,140 - DEBUG - Brightness: 125
2026-03-24 12:35:00,160 - DEBUG - Norm: 1.000000, Normalized shape: (512,)
2026-03-24 12:35:00,180 - DEBUG - Search result - ID: 5, Similarity: 0.423
```

## Key Implementation Details

### L2 Normalization (CRITICAL)

```python
def normalize_embedding(embedding):
    norm = np.linalg.norm(embedding)  # L2 norm
    return embedding / norm  # Ensures magnitude = 1.0
```

**Why it matters:**
- Cosine similarity requires unit vectors
- Without normalization, embedding magnitude affects false matches
- All embeddings must be normalized before search

### Cosine Similarity Search

```python
# In Milvus with COSINE metric:
similarity = dot_product(query, stored) / (||query|| * ||stored||)
# With L2 normalization: similarity = dot_product(query, stored)
```

### Threshold Logic

```
Similarity   | Decision
------------------------------------------
   0.85+    | → DEFINITELY DUPLICATE (same person)
   0.55-0.85| → LIKELY DUPLICATE (similar face)
   < 0.55   | → NEW VOTER (distinct face)
```

Default: **0.55** threshold ensures low false positives

## Database Schema

### Milvus Collection: `biometric_voters`

| Field | Type | Description |
|-------|------|-------------|
| `id` | INT64 | Auto-incremented primary key |
| `embedding` | FLOAT_VECTOR (512) | L2-normalized face embedding |
| `timestamp` | VARCHAR(50) | Registration timestamp (ISO format) |
| `metadata` | VARCHAR(200) | Additional info (optional) |

### Index
- **Type**: IvfFlat
- **Metric**: COSINE
- **Nlist**: 128 (clustering parameter)

## Troubleshooting

### "No face detected"
- Ensure good lighting
- Face must be 150-500 pixels wide
- Try moving closer to camera

### "Move closer / Move back"
- Adjust distance from camera
- Face must fill ~50% of oval guide

### "Center face"
- Keep nose within center ±60px
- Look straight at camera

### "Too dark / Too bright"
- Adjust room lighting
- Avoid glare or shadows on face

### Milvus Connection Error
```
Failed to connect to Milvus: Check your MILVUS_URI and MILVUS_TOKEN
```

**Fix:**
1. Verify credentials in `config.py`
2. Check internet connection
3. Ensure Zilliz cluster is running

### "No matching embedding found"
- This is normal for first-time voters
- System will insert the embedding and accept the vote

## Performance Metrics

Typical latency on modern hardware:

| Component | Time |
|-----------|------|
| MediaPipe Face Mesh | 15-30ms |
| ArcFace Embedding | 20-50ms |
| L2 Normalization | <1ms |
| Milvus Search | 10-50ms |
| **Total Pipeline** | **60-150ms** |

## Production Deployment Notes

1. **Security**: Store embeddings in encrypted database
2. **Rate Limiting**: Add request throttling per IP
3. **Audit Trail**: Log all authentication attempts with timestamps
4. **Backup**: Regular backups of Milvus vector database
5. **Monitoring**: Alert on abnormal similarity patterns
6. **Privacy**: Implement face image cleanup after embedding extraction

## API Reference

### Main Functions

#### `BiometricVotingSystem()`
```python
system = BiometricVotingSystem()
system.run()
```
Initializes and runs the full voting system

#### `verify_voter(embedding)`
```python
decision, similarity = verify_voter(embedding)
# Returns: ("✓ VOTE ACCEPTED", 0.42) or ("✗ ALREADY VOTED", 0.78)
```

#### `get_arcface_embedding(frame, face_app)`
```python
embedding = get_arcface_embedding(frame, face_app)
# Returns: 512-dim numpy array
```

#### `normalize_embedding(embedding)`
```python
normalized = normalize_embedding(embedding)
# Returns: L2-normalized embedding (magnitude = 1.0)
```

#### `search_embedding(embedding, top_k=1)`
```python
result = search_embedding(embedding)
# Returns: {"id": 123, "similarity": 0.72, "timestamp": "2026-03-24..."}
```

## Future Enhancements

- [ ] Multispectral face authentication (NIR + visible)
- [ ] Behavioral biometrics (gait, keystroke dynamics)
- [ ] Real-time 3D liveness (depth map verification)
- [ ] Blockchain voting record
- [ ] Distributed database replication
- [ ] Mobile app integration
- [ ] Age verification from embeddings

## License

This project is provided as-is for educational and authorized voting system use only.

## Support

For issues, check:
1. `biometric_voting.log` for detailed error messages
2. Configuration values in `config.py`
3. Zilliz Cloud account status
4. Camera device availability

---

**Version**: 1.0  
**Last Updated**: March 2026  
**Status**: Production Ready
