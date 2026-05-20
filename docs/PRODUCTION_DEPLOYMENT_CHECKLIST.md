# Production Deployment Checklist

## Pre-Deployment Verification

### 1. System Resources

- [ ] Server CPU: 4+ cores recommended
- [ ] Server RAM: 4 GB minimum (8 GB recommended)
- [ ] Storage: 10 GB for ArcFace models + database
- [ ] GPU (optional): NVIDIA CUDA 11.x for 3-5× speedup
- [ ] Network: Stable internet for Zilliz Cloud connection

### 2. Security Requirement

**CRITICAL: Do NOT deploy without addressing these:**

- [ ] Update `config.py` with real Zilliz credentials
- [ ] Store credentials in environment variables (NOT in code)
  ```bash
  export MILVUS_URI="https://xxx.zilliz.cloud:19530"
  export MILVUS_TOKEN="user:password"
  ```
  
  Update code to read from env:
  ```python
  import os
  MILVUS_URI = os.environ.get("MILVUS_URI", "YOUR_ZILLIZ_URI")
  MILVUS_TOKEN = os.environ.get("MILVUS_TOKEN", "YOUR_API_KEY")
  ```

- [ ] Enable HTTPS for Milvus connection (included by default with Zilliz Cloud)
- [ ] Set database password complexity requirements
- [ ] Restrict database access to voting systems only
- [ ] Enable audit logging for all votes
- [ ] Backup Milvus collection regularly

### 3. Camera Configuration

- [ ] Test camera at intended deployment location
- [ ] Verify 1280×720 resolution support
- [ ] Check lighting conditions (40-200 brightness range)
- [ ] Ensure USB cable length adequate (max 5m recommended)
- [ ] Test camera in actual voting environment
- [ ] Calibrate camera focus if manual adjustment available

### 4. Software Dependencies

- [ ] Python 3.8+ installed and working
- [ ] All packages from `requirements.txt` installed
- [ ] ArcFace model downloaded (buffalo_l)
- [ ] MediaPipe resources cached locally
- [ ] OpenCV video codec support verified

### 5. Network & Cloud

- [ ] Zilliz Cloud account created and active
- [ ] Cluster running and accessible
- [ ] API token valid and secure
- [ ] Database connection tested from deployment machine
- [ ] Firewall rules allow outbound HTTPS (port 19530)
- [ ] No rate limiting or IP blocking in place

### 6. Functional Testing

- [ ] Run `python setup.py` - all checks pass
- [ ] Run `python test_components.py` - all tests pass
- [ ] Test camera capture (cv2.imshow works)
- [ ] Test face detection (MediaPipe processes frames)
- [ ] Test embedding extraction (ArcFace generates vectors)
- [ ] Test Milvus connection and search
- [ ] Test duplicate detection (add 2 embeddings, verify match)

### 7. Data Integrity

- [ ] Verify database schema created correctly
  ```python
  # Check collection exists and has proper fields
  collection = Collection("biometric_voters")
  print(collection.schema)  # Should show id, embedding, timestamp, metadata
  ```

- [ ] Verify index created correctly
  ```python
  # Should see IvfFlat index with COSINE metric
  collection.get_indexes()
  ```

- [ ] Test insert operation with mock embedding
- [ ] Test search operation with same mock embedding
- [ ] Verify similarity score is between 0.5-1.0 for self-match

### 8. Logging & Monitoring

- [ ] Logging configured in `biometric_voting_system.py`
- [ ] Log file `biometric_voting.log` location not on system partition
- [ ] Log rotation enabled (prevent disk fill)
- [ ] Monitor similarity scores for drift
- [ ] Set up alerts for:
  - [ ] Connection failures to Milvus
  - [ ] Unusual similarity patterns (potential spoofing)
  - [ ] Processing latency > 200ms
  - [ ] Database size growth rate

### 9. Backup & Recovery

- [ ] Milvus database backed up daily
- [ ] Backup stored off-site (encrypted)
- [ ] Tested restore from backup
- [ ] Audit trail (voter IDs + timestamps) logged separately
- [ ] Emergency contact list for database admin

### 10. User Interface

- [ ] Oval guide clearly visible on screen
- [ ] Text feedback readable from 30cm distance
- [ ] Color-blind friendly (not just red/green)
  - [ ] Use shapes (✓/✗) in addition to colors
  - [ ] Test with color blindness simulator

- [ ] Keyboard controls working (q to quit)
- [ ] Display resolution compatible with projection/monitor

### 11. Edge Cases & Error Handling

- [ ] Test with no camera connected
  - Expected: Clear error message
  
- [ ] Test with Milvus offline
  - Expected: Connection error, graceful shutdown

- [ ] Test with invalid credentials
  - Expected: Authentication failure message

- [ ] Test with duplicate voter
  - Expected: "✗ ALREADY VOTED" decision

- [ ] Test with new voter
  - Expected: "✓ VOTE ACCEPTED" decision and insertion

- [ ] Test with poor lighting
  - Expected: "Too dark" / "Too bright" feedback

- [ ] Test with face off-center
  - Expected: "Center face" feedback

- [ ] Test with face too far
  - Expected: "Move closer" feedback

- [ ] Test with face too close
  - Expected: "Move back" feedback

- [ ] Test with face tilted
  - Expected: "Hold still" feedback

- [ ] Test with static image (spoofing)
  - Expected: "Blink required" rejection

### 12. Performance Baseline

Before production, establish baseline metrics:

```python
# Run performance test (add to test_components.py)
import time

frame_times = []
embedding_times = []
search_times = []

for i in range(100):
    # Time each component
    t1 = time.time()
    # ... MediaPipe detection
    t2 = time.time()
    frame_times.append(t2 - t1)
    
    # ... ArcFace embedding
    t3 = time.time()
    embedding_times.append(t3 - t2)
    
    # ... Milvus search
    t4 = time.time()
    search_times.append(t4 - t3)

print(f"Frame processing: {np.mean(frame_times)*1000:.1f}ms avg, {np.percentile(frame_times*1000, 95):.1f}ms p95")
print(f"Embedding: {np.mean(embedding_times)*1000:.1f}ms avg")
print(f"Search: {np.mean(search_times)*1000:.1f}ms avg")
```

Acceptable baseline:
- [ ] Frame processing: <50ms (20 FPS capable)
- [ ] Embedding: <100ms (can extract per frame)
- [ ] Search: <100ms (sub-second lookup)
- [ ] Total pipeline: <200ms (5 FPS worst case)

### 13. Compliance & Legal

- [ ] Local voting authority approved system
- [ ] Data privacy requirements met
  - [ ] GDPR compliance (if applicable)
  - [ ] Voter information encryption
  - [ ] Data retention policy defined

- [ ] Biometric data collection consent obtained
- [ ] Audit trail immutable and dated
- [ ] System meets accessibility requirements
  - [ ] Works with glasses/contact lenses
  - [ ] Supports different face sizes/shapes
  - [ ] No discrimination against demographics

### 14. Documentation

- [ ] README.md updated with deployment notes
- [ ] TECHNICAL_DOCUMENTATION.md reviewed by team
- [ ] Troubleshooting guide prepared
- [ ] Emergency procedures documented
- [ ] Contact information for support staff

### 15. Staff Training

- [ ] Election observers trained on system
- [ ] Poll workers understand UI feedback
- [ ] Technical support staff on standby
- [ ] Escalation procedures clear
- [ ] Manual voting backup available

---

## Production Hardening

### 1. Configuration Hardening

**config.py - Remove Placeholders:**
```python
# BEFORE (INSECURE)
MILVUS_URI = "YOUR_ZILLIZ_URI"
MILVUS_TOKEN = "YOUR_API_KEY"

# AFTER (SECURE)
import os
MILVUS_URI = os.environ.get("MILVUS_URI")
MILVUS_TOKEN = os.environ.get("MILVUS_TOKEN")

if not MILVUS_URI or not MILVUS_TOKEN:
    raise ValueError("MILVUS_URI and MILVUS_TOKEN must be set in environment")
```

### 2. Error Handling Enhancement

**Add Graceful Degradation:**
```python
class BiometricVotingSystem:
    def __init__(self):
        try:
            # ... initialization
        except Exception as e:
            logger.critical(f"System initialization failed: {e}")
            logger.critical("Switching to manual fallback voting")
            self.fallback_mode = True
```

### 3. Database Resilience

**Add Connection Retry:**
```python
def connect_milvus(max_retries=3):
    for attempt in range(max_retries):
        try:
            connections.connect(...)
            return True
        except Exception as e:
            logger.warning(f"Connection attempt {attempt+1} failed: {e}")
            if attempt < max_retries - 1:
                time.sleep(5)  # Wait before retry
    return False
```

### 4. Logging & Auditing

**Enable Comprehensive Logging:**
```python
# In biometric_voting_system.py
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        # Write to local file
        logging.FileHandler('voting_audit.log'),
        # Also write to syslog for centralized monitoring
        logging.handlers.SysLogHandler(address='/dev/log'),
        # Console for immediate feedback
        logging.StreamHandler()
    ]
)
```

**Every decision must be logged:**
```python
# Log template
logger.info({
    "timestamp": datetime.now().isoformat(),
    "event": "VOTE_DECISION",
    "decision": "ACCEPTED" | "REJECTED",
    "similarity": similarity_score,
    "face_size": face_width,
    "lighting": brightness,
    "embedding_norm": norm,
    "database_id": inserted_id
})
```

### 5. Health Checks

**Add System Health Monitoring:**
```python
def health_check():
    """Periodic health verification"""
    checks = {
        "camera": check_camera_health(),
        "milvus": check_milvus_connection(),
        "disk_space": check_disk_space(),
        "memory": check_memory_usage(),
    }
    
    all_healthy = all(checks.values())
    
    if not all_healthy:
        logger.critical(f"Health check failed: {checks}")
        # Alert administrator
    
    return all_healthy
```

---

## Monitoring in Production

### Key Metrics to Track

```
1. Vote Processing Metrics
   - Votes processed: count per hour
   - Acceptance rate: % VOTE_ACCEPTED
   - Rejection rate: % ALREADY_VOTED
   - Error rate: % INVALID / ALIGNMENT_FAILED / etc
   
2. System Performance
   - Average response time: milliseconds
   - 95th percentile latency: milliseconds
   - Frame processing rate: FPS
   - Database search time: milliseconds
   
3. Database Health
   - Total embeddings stored: count
   - Database size: GB
   - Search response time: milliseconds
   - Index health: status
   
4. Camera & Lighting
   - Face detection rate: % success
   - Alignment success rate: %
   - Average brightness: 0-255
   - Camera connectivity: status
   
5. Anomaly Detection
   - Similarity score distribution: histogram
   - Unusual spike in duplicates: alert
   - System latency degradation: alert
   - Connection failures: count
```

### Alert Thresholds

```
CRITICAL:
- [ ] Milvus connection offline > 1 minute
- [ ] Vote rejection rate > 20%
- [ ] Response time > 500ms
- [ ] Database disk full

WARNING:
- [ ] Response time > 300ms
- [ ] Face detection rate < 80%
- [ ] Database disk usage > 80%
- [ ] Unusual similarity pattern detected
```

---

## Disaster Recovery

### Backup Schedule

```
Daily:
├─ Milvus collection snapshot
├─ Voting audit log
└─ System configuration

Weekly:
└─ Full database backup (off-site)

Monthly:
└─ Archive old logs
```

### Recovery Procedures

1. **Connection Lost (Milvus):**
   - Alert: Connection lost
   - Action: Retry with exponential backoff
   - Fallback: Manual voting enabled
   - Recovery: All votes held until connection restored

2. **Database Corruption:**
   - Alert: Search returned invalid results
   - Action: Stop voting collection
   - Recovery: Restore from latest backup
   - Verification: Audit trail integrity check

3. **Camera Failure:**
   - Alert: No frames received for 5 sec
   - Action: Switch to secondary camera (if available)
   - Fallback: Manual voter registration
   - Recovery: Inspect USB connection

### Rollback Procedure

If system behaves unexpectedly:

1. Record system state (logs, last successful vote ID)
2. Stop biometric voting
3. Switch to manual/backup voting
4. Investigate root cause
5. Test fix on staging environment
6. Reintroduce biometric system carefully

---

## Compliance Verification

### CCTV & Recording

- [ ] Verify if recording face images is legally compliant
- [ ] If recording required: ensure GDPR-compliant storage
- [ ] If not: embeddings should be stored, not images
  ```python
  # SAFE - Store only embedding and metadata
  insert_embedding(embedding, metadata="voter_id_hash")
  
  # UNSAFE - Store face image
  # cv2.imwrite(f"voter_{id}.jpg", face_image)  # DON'T DO THIS
  ```

### Accessibility

- [ ] System supports users with glasses
- [ ] Lighting suitable for low-vision users
- [ ] Works with different facial features/ethnicities
- [ ] Alternative voting method available

### Audit Trail

Every vote must create immutable record:
```python
{
    "timestamp": "2026-03-24T15:30:45.123Z",
    "poll_number": 5,
    "embedding_id": 12345,
    "similarity_score": 0.32,
    "decision": "VOTE_ACCEPTED",
    "hash": "sha256(previous_record + current_record)"  # Chain
}
```

---

## Sign-Off

Before going live:

```
System Validation
[ ] All tests passing
[ ] All security checklist items completed
[ ] Performance baselines established
[ ] Backups tested and verified
[ ] Staff trained and ready
[ ] Legal/compliance approval obtained

Administrator Sign-Off:
Name: ________________________
Date: ________________________
Signature: ____________________

Election Official Sign-Off:
Name: ________________________
Date: ________________________
Signature: ____________________
```

---

**Document Version:** 1.0  
**Last Updated:** March 2026  
**Status:** Ready for Production Deployment
