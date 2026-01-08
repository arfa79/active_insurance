# 🛡️ Active Insurance - AI Safety Platform

> **Real-Time Industrial Safety Monitoring with Computer Vision**  
> *AI-Powered EHS Solution for Workplace Safety*

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red.svg)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-green.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

## 🎯 Overview

Active Insurance is an AI-powered industrial safety platform that uses computer vision to detect dangerous situations in real-time:

- **Detect** forklifts, workers, and vehicles in real-time using YOLOv8
- **Alert** when dangerous proximity is detected (danger zone events)
- **Analyze** safety data with interactive charts and event logs
- **Demonstrate** the value of proactive safety monitoring

### Real-World Statistics (OSHA/NSC Data)

| Statistic | Value |
|-----------|-------|
| Forklift injuries per year (US) | 34,900 |
| Forklift fatalities per year | 85 |
| Average injury cost | $48,000 |
| Incidents preventable with AI | 80% |

### The Dual Benefit Model

| For Businesses | For Insurers |
|----------------|--------------|
| ✅ Prevent workplace accidents | ✅ Accurate risk assessment |
| ✅ Reduce workers' comp claims | ✅ Fewer claim payouts |
| ✅ **Save 10-30% on premiums** | ✅ **Proactive loss prevention** |

## 🚀 Quick Start

### Installation

```bash
# Clone or navigate to the project directory
cd active_insurance

# Install dependencies
pip install -r requirements.txt

# Or install manually
pip install streamlit ultralytics opencv-python numpy plotly
```

### Run the Application

```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

## 📹 Features

### Landing Page
- Professional product introduction with real-world statistics
- How It Works section with step-by-step explanation
- Industry applications (Manufacturing, Logistics, Construction, Warehousing)
- Case study results from real EHS implementations

### Real-Time Detection
- **YOLOv8** object detection (nano, small, or medium models)
- **Person detection** - Green bounding boxes
- **Vehicle/Forklift detection** - Orange bounding boxes
- **Proximity alerts** - Red danger zones when too close

### Smart Alerting
- Real-time danger event counting with debouncing
- Flashing red border on danger detection
- Visual connection lines between danger pairs
- Timestamped event logging

### Analytics Dashboard
- Interactive **Plotly charts** for danger events over time
- Danger event history table with timestamps
- Real-time safety metrics based on session data
- Value propositions based on actual detections (no fake calculator)

### User Experience
- 🎨 Modern dark theme with professional styling
- 📹 Video upload with loading states and confirmation
- ⚙️ Adjustable sensitivity controls
- 📊 Real-time FPS monitoring

## 🎮 How to Use

1. **Landing Page**
   - Learn about the product with real-world statistics
   - Understand the value proposition for businesses and insurers

2. **Monitor Tab**
   - Upload a video file to analyze
   - Watch real-time detection with bounding boxes
   - See danger alerts when forklifts approach workers

3. **Analytics Tab**
   - View danger events chart (Plotly interactive)
   - Review event history with timestamps
   - Understand value based on real session data

4. **Adjust Settings** (Sidebar)
   - Model: `yolov8n.pt` (fast) → `yolov8m.pt` (accurate)
   - Confidence: Detection threshold (default 0.5)
   - Proximity: Distance for danger alerts (default 150px)

## 🔧 Configuration

Key settings in `app.py`:

```python
class Config:
    CONFIDENCE_THRESHOLD = 0.5      # Detection confidence
    PROXIMITY_THRESHOLD_PIXELS = 150 # Distance for danger
    IOU_THRESHOLD = 0.15            # Overlap threshold
    
    # Real-world statistics (OSHA/NSC)
    STATS = {
        "fatalities": 5283,      # Worker fatalities (2023)
        "injuries": 34900,       # Forklift injuries/year
        "forklift_deaths": 85,   # Forklift fatalities/year
        "avg_cost": 48000,       # Average injury cost
        "preventable": 80        # % preventable with AI
    }
```

## 📊 Detection Classes

The system uses COCO-trained YOLOv8 models:

| Class | COCO ID | Color | Notes |
|-------|---------|-------|-------|
| Person | 0 | 🟢 Green | Pedestrians/Workers |
| Car | 2 | 🟠 Orange | Industrial vehicles |
| Bus | 5 | 🟠 Orange | Large vehicles |
| Truck | 7 | 🟠 Orange | Forklifts often classified here |

> **Note**: For production, train a custom model with forklift-specific data

## 💰 Value Proposition

Based on OSHA and National Safety Council data:

| Metric | Value | Source |
|--------|-------|--------|
| Forklift injuries/year (US) | 34,900 | OSHA |
| Forklift fatalities/year | 85 | OSHA |
| Average injury cost | $48,000 | NSC |
| Incidents preventable with AI | 80% | Industry research |

**Active Insurance delivers:**
- Real-time danger detection (not after-the-fact)
- Data-driven analytics for safety decisions
- Premium reduction opportunities for proven safety
- Comprehensive event logging for compliance

## 🛠️ Tech Stack

- **Streamlit** - Web UI and dashboard
- **Ultralytics YOLOv8** - Object detection
- **OpenCV** - Video processing
- **Plotly** - Interactive analytics charts
- **NumPy** - Numerical calculations

## 📁 Project Structure

```
active_insurance/
├── app.py              # Main Streamlit application
├── requirements.txt    # Python dependencies
├── README.md          # This file
└── LICENSE            # MIT License
```

## 🔮 Future Enhancements

- [ ] Custom forklift-trained YOLO model
- [ ] Multi-camera support
- [ ] Cloud deployment (AWS/GCP)
- [ ] Database integration for analytics
- [ ] Email/SMS alert notifications
- [ ] Historical trend analysis
- [ ] API for insurance integrations

## 📜 License

MIT License - See [LICENSE](LICENSE) for details

## 🙏 Acknowledgments

- Inspired by [Protex AI](https://www.protex.ai/) - Leaders in proactive workplace safety
- [Ultralytics](https://ultralytics.com/) - YOLOv8 development
- [Streamlit](https://streamlit.io/) - Amazing Python web framework

---

<div align="center">
  <strong>Built for Investor Demo | Proactive Safety AI Platform</strong>
  <br>
  <em>Reducing incidents. Saving lives. Cutting costs.</em>
</div>