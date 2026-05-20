# Command Reference Card

## Quick Commands

### Activate Virtual Environment
```powershell
cd "c:\Users\Lenovo\Desktop\my_pro"
.\venv\Scripts\Activate.ps1
```

### Validate System (No Camera Required)
```powershell
python validate_system.py
```

### Run Full System (Camera Required)
```powershell
python biometric_voting_system.py
```

### Component Tests
```powershell
python test_components.py
```

### Run Setup Wizard
```powershell
python setup.py
```

---

## Configuration

### Edit Configuration
```powershell
notepad config.py
```

**Key settings to update:**
```python
MILVUS_URI = "https://your-cluster.zilliz.cloud:19530"
MILVUS_TOKEN = "user:password"
```

---

## Package Management

### List Installed Packages
```powershell
pip list
```

### Update a Package
```powershell
pip install --upgrade package_name
```

### Reinstall All Requirements
```powershell
pip install -r requirements.txt --force-reinstall
```

### Check Specific Package
```powershell
pip show mediapipe
```

---

## Troubleshooting Commands

### Check MediaPipe
```powershell
python -c "import mediapipe as mp; print('MediaPipe OK'); fm = mp.solutions.face_mesh.FaceMesh(); print('Face Mesh OK')"
```

### Check NumPy
```powershell
python -c "import numpy as np; print('NumPy:', np.__version__)"
```

### Check OpenCV
```powershell
python -c "import cv2; print('OpenCV:', cv2.__version__)"
```

### Check All Core Modules
```powershell
python validate_system.py
```

---

## Logging & Debugging

### View System Logs
```powershell
Get-Content biometric_voting.log -Tail 50
```

### Clear Old Logs
```powershell
Remove-Item biometric_voting.log
```

### Run with Debug Output
Edit `config.py`:
```python
ENABLE_DEBUG_LOGS = True
```

---

## Virtual Environment Management

### Create Fresh venv
```powershell
Remove-Item -Recurse -Force venv
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Deactivate venv
```powershell
deactivate
```

### Check Active venv
```powershell
Write-Host $env:VIRTUAL_ENV
```

---

## File Operations

### Check File Sizes
```powershell
Get-ChildItem -Path "." -Recurse -File | Select-Object Name, Length | Sort-Object Length -Descending
```

### Clean Project (Remove Logs/Cache)
```powershell
Remove-Item biometric_voting.log
Remove-Item test_output.txt
Remove-Item __pycache__ -Recurse -Force -ErrorAction SilentlyContinue
```

### List Python Files
```powershell
Get-ChildItem -Filter "*.py" -Recurse
```

---

## Testing & Validation

### Full System Test
```powershell
python validate_system.py
```

### Individual Component Tests
```powershell
# L2 Normalization
python -c "import numpy as np; e = np.random.randn(512); print(np.linalg.norm(e/np.linalg.norm(e)))"

# Cosine Similarity
python -c "import numpy as np; a=np.random.randn(512); b=np.random.randn(512); a/=np.linalg.norm(a); b/=np.linalg.norm(b); print(np.dot(a,b))"

# Face Landmarks Simulation
python -c "import numpy as np; lm = np.random.rand(468,3); print(f'Landmarks shape: {lm.shape}')"
```

---

## System Information

### Python Version
```powershell
python --version
```

### Pip Version
```powershell
pip --version
```

### Virtual Environment Status
```powershell
python -c "import sys; print(f'venv: {sys.prefix}')"
```

### Current Directory
```powershell
Get-Location
```

---

## Camera & OpenCV

### Check Camera Access
```powershell
python -c "import cv2; cap = cv2.VideoCapture(0); print('Camera OK' if cap.isOpened() else 'Camera FAILED'); cap.release()"
```

### List Available Cameras
```powershell
# PowerShell - Check device manager
Get-PnpDevice -Class Camera
```

---

## Milvus/Zilliz Cloud

### Check Milvus Connection
```powershell
python -c "from pymilvus import connections; connections.connect(alias='default', uri='YOUR_URI', token='YOUR_TOKEN'); print('Connected!')"
```

### List Collections
```powershell
python -c "from pymilvus import utility, connections; connections.connect(); print(utility.list_collections())"
```

---

## Performance Monitoring

### Check System Resources
```powershell
Get-Process python | Select-Object Name, CPU, Memory
```

### Monitor Disk Usage
```powershell
Get-ChildItem -Path "." -Recurse | Measure-Object -Property Length -Sum | Select-Object Count, @{Name="SizeGB";Expression={[math]::Round($_.Sum/1GB,2)}}
```

---

## Documentation

### View README
```powershell
notepad README.md
```

### View Technical Docs
```powershell
notepad TECHNICAL_DOCUMENTATION.md
```

### View Self-Healing Report
```powershell
notepad SELF_HEALING_REPORT.md
```

### View Quick Start
```powershell
notepad QUICK_START.md
```

### View Deployment Checklist
```powershell
notepad PRODUCTION_DEPLOYMENT_CHECKLIST.md
```

---

## Emergency/Reset

### Full Clean Reset
```powershell
# Remove venv
Remove-Item -Recurse -Force venv

# Remove logs
Remove-Item biometric_voting.log -ErrorAction SilentlyContinue

# Remove cache
Remove-Item __pycache__ -Recurse -Force -ErrorAction SilentlyContinue
Remove-Item -Path "*.pyc" -Force -ErrorAction SilentlyContinue

# Recreate venv and install
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Validate
python validate_system.py
```

---

## Quick Help Menu

```powershell
# Display this file
notepad COMMANDS.md

# Check system
python validate_system.py

# Run system
python biometric_voting_system.py

# View logs
Get-Content biometric_voting.log -Tail 20

# Edit config
notepad config.py
```

---

**Version:** 1.0  
**Last Updated:** March 24, 2026  
**Status:** Ready for Production

Quick reference for all common commands. For detailed help, see:
- **QUICK_START.md** - Getting started
- **SELF_HEALING_REPORT.md** - System fix details
- **README.md** - Full documentation
