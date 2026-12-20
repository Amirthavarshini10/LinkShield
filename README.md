# LinkShield – Complete Digital Threat Protection Platform

**LinkShield** is a web-based digital threat protection platform designed to identify suspicious URLs, phishing attempts, fraudulent job offers, fake shopping websites, QR code threats and shortened URL risks.

The platform combines rule-based detection, machine learning, URL analysis and domain intelligence to help users identify potential online threats through a unified interface.

---

## 1. Project Overview

Online scams and digital threats are becoming increasingly sophisticated. Fraudulent websites, fake employment opportunities, phishing links and malicious QR codes can expose users to financial loss and data theft.

LinkShield aims to provide a centralized platform that analyzes different types of digital threats and presents understandable risk assessments, detection reasons and safety recommendations.

## 2. Key Features

### Six Core Protection Modules

1. **Phishing Detection**
   - Identifies suspicious login and account verification links.
   - Detects possible brand impersonation.
   - Examines suspicious URL patterns.

2. **Fake Job Detection**
   - Analyzes suspicious job and internship offers.
   - Identifies registration fee requests and guaranteed-job claims.
   - Detects common fraudulent recruitment patterns.

3. **Fake Shopping Detection**
   - Examines suspicious shopping offers.
   - Identifies unusually large discounts and advance payment requests.
   - Detects potential shopping fraud indicators.

4. **Malicious URL Detection**
   - Analyzes URLs for suspicious patterns.
   - Checks domain structure and URL characteristics.
   - Identifies potentially unsafe links.

5. **QR Code Threat Detection**
   - Decodes uploaded QR code images.
   - Analyzes URLs extracted from QR codes.
   - Supports plain-text QR content classification.
   - Does not automatically visit the decoded URL.

6. **Shortened URL Analysis**
   - Expands supported shortened URLs.
   - Examines redirect chains.
   - Analyzes the final destination URL.

### Additional Capabilities

- **Message Scam Detection:** Analyzes suspicious messages using rule-based detection and machine learning.
- **Domain Intelligence:** Provides DNS information, SSL certificate verification and domain registration information through RDAP.
- **Risk Assessment:** Classifies scan results into risk categories and provides explanations.
- **Scan History:** Stores scan results in an SQLite database.
- **Dashboard and Analytics:** Displays scan statistics and risk distributions.
- **PDF Reports:** Generates downloadable scan reports.
- **CSRF Protection:** Uses Flask-WTF to protect form submissions.

## 3. Technology Stack

| Component | Technology |
|---|---|
| Frontend | HTML, CSS, JavaScript |
| Backend | Python, Flask |
| Database | SQLite |
| Machine Learning | Scikit-learn, NumPy, SciPy |
| URL Analysis | Python, Requests |
| QR Code Processing | OpenCV |
| Domain Intelligence | DNS, SSL, RDAP |
| PDF Generation | ReportLab |
| Environment Management | Python Virtual Environment |
| Development Environment | Visual Studio Code |

## 4. Project Structure

```text
LinkShield_New/
│
├── app.py
├── config.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── database/
│   ├── __init__.py
│   └── db.py
│
├── detection/
│   ├── url_scanner.py
│   ├── phishing_detector.py
│   ├── job_scam_detector.py
│   ├── shopping_scam_detector.py
│   ├── message_scam_detector.py
│   ├── qr_detector.py
│   ├── shortened_url_scanner.py
│   ├── redirect_checker.py
│   └── unified_detector.py
│
├── intelligence/
│   ├── domain_intelligence.py
│   ├── explanation_engine.py
│   └── risk_engine.py
│
├── ml/
│   ├── dataset.csv
│   ├── model.json
│   ├── category_model.json
│   ├── predict.py
│   ├── predict_category.py
│   └── ...
│
├── static/
│   ├── css/
│   └── js/
│
├── templates/
│   ├── base.html
│   ├── index.html
│   ├── dashboard.html
│   ├── history.html
│   ├── result.html
│   ├── scan_details.html
│   └── about.html
│
├── tests/
│
└── backups/
```

*Note: Some development, backup and generated files are omitted from this overview.*

## 5. Installation and Setup

### Prerequisites

- Python 3.13
- Visual Studio Code
- Git (optional, for version control)

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd LinkShield_New
```

Alternatively, download and extract the project ZIP file.

### Step 2: Create a Virtual Environment

```bash
python -m venv .venv
```

### Step 3: Activate the Virtual Environment

**Windows PowerShell:**

```powershell
.venv\Scripts\Activate.ps1
```

### Step 4: Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 5: Configure Environment Variables

Create a `.env` file in the project root.

Add:

```env
SECRET_KEY=replace_with_a_secure_random_secret
FLASK_DEBUG=False
```

Generate a secure secret key using:

```bash
python -c "import secrets; print(secrets.token_hex(32))"
```

Use the generated value as your `SECRET_KEY`.

Never publish your `.env` file or share your secret key.

### Step 6: Run the Application

```bash
python app.py
```

Open the local application URL displayed in the terminal, typically:

```text
http://127.0.0.1:5000/
```

## 6. Database

LinkShield uses SQLite to maintain scan history and related analysis information.

The application database is stored locally at:

```text
database/linkshield.db
```

The database schema supports scan information, risk assessments, machine learning predictions, shortened URL analysis and domain intelligence.

The application initializes and migrates the database schema while preserving existing records.

The local database is excluded from the Git repository to protect stored scan information.

## 7. Risk Assessment

LinkShield provides risk classifications to communicate the results of its analysis.

| Risk Level | Meaning |
|---|---|
| Low | No significant suspicious indicators detected |
| Medium | Suspicious indicators identified |
| High | Multiple or significant threat indicators identified |
| Unverified Content | Content could not be verified as a URL or known threat |

Risk classifications are based on the available detection evidence. A low-risk result does not guarantee that a website or message is safe.

## 8. Testing

The application has been checked using Flask's test client and manual smoke tests.

Verified areas include:

- Homepage and application routes.
- CSRF protection.
- Scan history and individual scan details.
- PDF report generation.
- URL scanning.
- Phishing detection.
- Fake job detection.
- Fake shopping detection.
- Message scam detection.
- Database preservation.

The five primary scanner routes returned successful HTTP responses during isolated testing.

**Note:** A formal automated pytest suite has not yet been implemented.


## 9. Security Considerations

- Never expose environment variables or secret keys.
- Uploaded files are subject to validation and size restrictions.
- QR code URL analysis does not automatically open the extracted URL.
- Domain intelligence checks provide technical evidence, not a guarantee of legitimacy.
- Users should independently verify suspicious websites, job offers and payment requests.
- The platform's risk assessment should be treated as an additional safety layer rather than a substitute for security verification.

## 10. Future Enhancements

- Improved detection accuracy using larger and more diverse datasets.
- Expanded threat intelligence integration.
- Enhanced real-time URL monitoring.
- Additional QR code threat analysis.
- Improved explainable machine learning predictions.
- More advanced security analytics and reporting.

## 11. Author

**Project:** LinkShield – Complete Digital Threat Protection Platform

**Project Type:** Final Year Academic Project

**Developer:** Amirtha Varshini S

---

*LinkShield – Analyze. Detect. Stay Protected.*