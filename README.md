# 💧 Water Potability Prediction App

![Python](https://img.shields.io/badge/python-3.7%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Flask](https://img.shields.io/badge/flask-web--framework-orange)

A machine learning-powered web application that predicts water potability based on physicochemical properties using WHO/BIS standards.

## 🌊 Overview

This application analyzes water quality data and predicts whether water is safe for human consumption. It uses machine learning algorithms to evaluate various physicochemical parameters against internationally recognized standards.

## ✨ Features

- **Dual Model Support**: Uses both H2O AutoML (primary) and scikit-learn (fallback) for predictions
- **Web Interface**: Clean, responsive web UI with dark/light theme toggle
- **Interactive Visualizations**: Dynamic charts using Chart.js for data insights
- **Batch Processing**: Upload CSV files for bulk water quality analysis
- **Comprehensive Metrics**: Detailed performance metrics and evaluation reports
- **Sample Data**: Built-in sample dataset for testing

## 🛠️ Tech Stack

- **Backend**: Python, Flask
- **Machine Learning**: Scikit-learn, H2O AutoML
- **Data Processing**: Pandas, NumPy
- **Visualization**: Chart.js, Matplotlib, Seaborn
- **Frontend**: HTML5, CSS3, Bootstrap 5, JavaScript

## 📊 Parameters Analyzed

The application evaluates water quality based on the following parameters:
- pH Level
- Total Dissolved Solids (TDS)
- Biochemical Oxygen Demand (BOD)
- Dissolved Oxygen Saturation
- Turbidity
- Iron (Fe), Fluoride (F), Sulfate (SO4)
- Chloride (Cl), Nitrate (NO3-N), Lead (Pb)
- Alkalinity, Calcium (Ca), Magnesium (Mg)
- Zinc (Zn), Manganese (Mn), Mercury (Hg)
- Cadmium (Cd), Copper (Cu), Selenium (Se)
- Nickel (Ni), Chromium (Cr)

## 🚀 Installation

1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd water-potability-prediction
   ```

2. Install required packages:
   ```bash
   pip install -r requirements.txt
   ```

3. (Optional) Install Java 8+ for H2O AutoML support

4. Run the application:
   ```bash
   python app.py
   ```

5. Access the application at `http://localhost:5000`

## 📈 Usage

1. Navigate to the web interface
2. Upload a CSV file containing water quality data
3. View predictions and visualizations
4. Download results for further analysis

## 📁 Project Structure

```
water-potability-prediction/
├── app.py                 # Flask web application
├── requirements.txt       # Python dependencies
├── .gitignore            # Git ignore file
├── data/                 # Sample data and preprocessing
│   ├── preprocessing.py   # Data cleaning utilities
│   └── sample_water_data.csv
├── model/                # Machine learning models
│   ├── h2o_automl.py     # H2O AutoML implementation
│   └── sklearn_model.py  # Scikit-learn models
├── utils/                # Utility functions
│   └── evaluation.py     # Model evaluation tools
├── templates/            # HTML templates
└── uploads/              # Uploaded files (ignored in git)
```

## 🧪 Data Requirements

The input CSV file should contain columns for the physicochemical parameters listed above. Missing values are automatically handled using column mean imputation.

## 📚 Standards Compliance

Water potability is determined based on thresholds from:
- World Health Organization (WHO) Guidelines
- Bureau of Indian Standards (BIS)

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- WHO and BIS for water quality standards
- H2O.ai for the AutoML platform
- Scikit-learn community for machine learning tools

---

Made with ❤️ for clean water access worldwide