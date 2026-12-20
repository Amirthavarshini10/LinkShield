
document.addEventListener("DOMContentLoaded", function () {

    // ==========================================
    // 1. THEME MANAGEMENT
    // ==========================================

    const themeToggle = document.getElementById("themeToggle");
    const themeIcon = document.getElementById("themeIcon");
    const themeText = document.getElementById("themeText");

    const root = document.documentElement;
    const themeStorageKey = "linkshield-theme";

    function getSystemTheme() {
        return window.matchMedia &&
            window.matchMedia("(prefers-color-scheme: dark)").matches
            ? "dark"
            : "light";
    }

    function getSavedTheme() {
        try {
            const savedTheme = localStorage.getItem(themeStorageKey);

            if (["dark", "light", "system"].includes(savedTheme)) {
                return savedTheme;
            }
        } catch (error) {
            console.warn("Unable to read saved theme preference.");
        }

        return "system";
    }

    let selectedTheme = getSavedTheme();

    function applyTheme(theme) {

        selectedTheme = theme;

        const activeTheme = theme === "system"
            ? getSystemTheme()
            : theme;

        root.setAttribute("data-theme", activeTheme);

        if (themeIcon && themeText) {

            if (activeTheme === "dark") {
                themeIcon.textContent = "☀️";
                themeText.textContent = "Light mode";
            } else {
                themeIcon.textContent = "🌙";
                themeText.textContent = "Dark mode";
            }
        }
    }

    function saveTheme(theme) {
        try {
            localStorage.setItem(themeStorageKey, theme);
        } catch (error) {
            console.warn("Unable to save theme preference.");
        }
    }

    applyTheme(selectedTheme);

    if (themeToggle) {
        themeToggle.addEventListener("click", function () {

            const currentTheme = root.getAttribute("data-theme");
            const newTheme = currentTheme === "dark"
                ? "light"
                : "dark";

            selectedTheme = newTheme;

            saveTheme(newTheme);
            applyTheme(newTheme);
        });
    }

    // Update automatically when the system theme changes.
    if (window.matchMedia) {

        const systemThemeQuery = window.matchMedia(
            "(prefers-color-scheme: dark)"
        );

        function handleSystemThemeChange() {
            if (selectedTheme === "system") {
                applyTheme("system");
            }
        }

        if (systemThemeQuery.addEventListener) {
            systemThemeQuery.addEventListener(
                "change",
                handleSystemThemeChange
            );
        } else if (systemThemeQuery.addListener) {
            systemThemeQuery.addListener(handleSystemThemeChange);
        }
    }


    // ==========================================
    // 2. SCAN SERVICE CONFIGURATION
    // ==========================================

    const services = {

        url: {
            title: "URL Scanner",
            description: "Enter a website URL to analyze suspicious patterns.",
            label: "Website URL",
            placeholder: "Example: https://example.com"
        },

        phishing: {
            title: "Phishing Detection",
            description: "Enter a URL to check for possible phishing indicators.",
            label: "Website URL",
            placeholder: "Enter the suspicious website URL..."
        },

        job: {
            title: "Job Scam Detection",
            description: "Paste a job offer or recruitment message to analyze it.",
            label: "Job Description",
            placeholder: "Paste the job offer, salary details, payment requests or recruitment message..."
        },

        shopping: {
            title: "Shopping Scam Detection",
            description: "Enter shopping website details or an online offer.",
            label: "Shopping Information",
            placeholder: "Paste the product offer, website information, discount or payment details..."
        },

        message: {
            title: "Message Scam Detection",
            description: "Paste an SMS or message to check for scam indicators.",
            label: "Suspicious Message",
            placeholder: "Paste the SMS, WhatsApp message or suspicious text..."
        }
    };


    // ==========================================
    // 3. SCANNER ELEMENTS
    // ==========================================

    const cards = document.querySelectorAll(".service-card");

    const scanner = document.getElementById("scanner");
    const qrScanner = document.getElementById("qrScanner");
    const shortenedUrlScanner = document.getElementById("shortenedUrlScanner");

    const scanType = document.getElementById("scan_type");
    const scannerTitle = document.getElementById("scannerTitle");
    const scannerDescription = document.getElementById("scannerDescription");
    const contentLabel = document.getElementById("contentLabel");
    const content = document.getElementById("content");

    const backButton = document.getElementById("backToServices");
    const backFromQR = document.getElementById("backFromQR");
    const backFromShortenedUrl = document.getElementById(
        "backFromShortenedUrl"
    );

    const qrImage = document.getElementById("qr_image");
    const qrScanForm = document.getElementById("qrScanForm");

    const shortenedUrlInput = document.getElementById("shortened_url");
    const shortenedUrlForm = document.getElementById("shortenedUrlForm");

    const servicesSection = document.getElementById("services");


    // ==========================================
    // 4. SHOW AND HIDE SCANNER SECTIONS
    // ==========================================

    function hideAllScanners() {

        if (scanner) {
            scanner.hidden = true;
        }

        if (qrScanner) {
            qrScanner.hidden = true;
        }

        if (shortenedUrlScanner) {
            shortenedUrlScanner.hidden = true;
        }
    }

    function returnToServices() {

        hideAllScanners();

        if (servicesSection) {
            servicesSection.scrollIntoView({
                behavior: "smooth",
                block: "start"
            });
        }
    }


    // ==========================================
    // 5. SERVICE CARD FUNCTIONALITY
    // ==========================================

    cards.forEach(function (card) {

        card.addEventListener("click", function () {

            const selectedType = card.dataset.scanType;

            // QR scanner uses a separate image upload form.
            if (selectedType === "qr") {

                hideAllScanners();

                if (!qrScanner) {
                    console.error("QR scanner section was not found.");
                    return;
                }

                if (qrImage) {
                    qrImage.value = "";
                }

                qrScanner.hidden = false;

                qrScanner.scrollIntoView({
                    behavior: "smooth",
                    block: "start"
                });

                return;
            }

            // Shortened URL analyzer uses its own form.
            if (selectedType === "shortened_url") {

                hideAllScanners();

                if (!shortenedUrlScanner) {
                    console.error(
                        "Shortened URL scanner section was not found."
                    );
                    return;
                }

                if (shortenedUrlInput) {
                    shortenedUrlInput.value = "";
                }

                shortenedUrlScanner.hidden = false;

                shortenedUrlScanner.scrollIntoView({
                    behavior: "smooth",
                    block: "start"
                });

                setTimeout(function () {
                    if (shortenedUrlInput) {
                        shortenedUrlInput.focus();
                    }
                }, 400);

                return;
            }

            // Existing text-based scanner functionality.
            const service = services[selectedType];

            if (
                !service ||
                !scanner ||
                !scanType ||
                !scannerTitle ||
                !scannerDescription ||
                !contentLabel ||
                !content
            ) {
                return;
            }

            hideAllScanners();

            scanType.value = selectedType;
            scannerTitle.textContent = service.title;
            scannerDescription.textContent = service.description;
            contentLabel.textContent = service.label;
            content.placeholder = service.placeholder;

            content.value = "";

            scanner.hidden = false;

            scanner.scrollIntoView({
                behavior: "smooth",
                block: "start"
            });

            setTimeout(function () {
                content.focus();
            }, 400);
        });
    });


    // ==========================================
    // 6. BACK TO SERVICE CARDS
    // ==========================================

    if (backButton) {
        backButton.addEventListener("click", function () {
            returnToServices();
        });
    }

    if (backFromQR) {
        backFromQR.addEventListener("click", function () {
            returnToServices();
        });
    }

    if (backFromShortenedUrl) {
        backFromShortenedUrl.addEventListener("click", function () {
            returnToServices();
        });
    }


    // ==========================================
    // 7. TEXT SCAN FORM VALIDATION
    // ==========================================

    const scanForm = document.getElementById("scanForm");

    if (scanForm && content) {

        scanForm.addEventListener("submit", function (event) {

            if (!content.value.trim()) {
                event.preventDefault();

                alert("Please enter content to analyze.");
                content.focus();

                return;
            }

            if (content.value.length > 20000) {
                event.preventDefault();

                alert("Content must not exceed 20,000 characters.");
            }
        });
    }


    // ==========================================
    // 8. QR IMAGE FORM VALIDATION
    // ==========================================

    if (qrScanForm && qrImage) {

        qrScanForm.addEventListener("submit", function (event) {

            const file = qrImage.files[0];

            if (!file) {
                event.preventDefault();

                alert("Please select a QR code image.");
                qrImage.focus();

                return;
            }

            const allowedExtensions = [
                "png",
                "jpg",
                "jpeg",
                "webp"
            ];

            const fileName = file.name.toLowerCase();
            const extension = fileName.includes(".")
                ? fileName.split(".").pop()
                : "";

            if (!allowedExtensions.includes(extension)) {
                event.preventDefault();

                alert(
                    "Unsupported image format. Please select PNG, JPG, JPEG or WEBP."
                );

                qrImage.value = "";
                return;
            }

            const maxSize = 5 * 1024 * 1024;

            if (file.size > maxSize) {
                event.preventDefault();

                alert("Image size must not exceed 5 MB.");

                qrImage.value = "";
                return;
            }

            if (file.size === 0) {
                event.preventDefault();

                alert("The selected image is empty.");

                qrImage.value = "";
                return;
            }
        });
    }


    // ==========================================
    // 9. SHORTENED URL FORM VALIDATION
    // ==========================================

    if (shortenedUrlForm && shortenedUrlInput) {

        shortenedUrlForm.addEventListener("submit", function (event) {

            const submittedUrl = shortenedUrlInput.value.trim();

            if (!submittedUrl) {
                event.preventDefault();

                alert("Please enter a shortened URL.");
                shortenedUrlInput.focus();

                return;
            }

            if (submittedUrl.length > 2048) {
                event.preventDefault();

                alert("URL must not exceed 2048 characters.");
                return;
            }

            let parsedUrl;

            try {
                parsedUrl = new URL(submittedUrl);
            } catch (error) {
                event.preventDefault();

                alert("Please enter a valid URL.");
                shortenedUrlInput.focus();

                return;
            }

            if (
                parsedUrl.protocol !== "http:" &&
                parsedUrl.protocol !== "https:"
            ) {
                event.preventDefault();

                alert("Only HTTP and HTTPS URLs are supported.");
                shortenedUrlInput.focus();

                return;
            }

            if (parsedUrl.username || parsedUrl.password) {
                event.preventDefault();

                alert("URLs containing embedded credentials are not allowed.");
                shortenedUrlInput.focus();

                return;
            }
        });
    }


    // ==========================================
    // 10. HISTORY SEARCH AND FILTERS
    // ==========================================

    const searchInput = document.getElementById("historySearch");
    const riskFilter = document.getElementById("riskFilter");
    const categoryFilter = document.getElementById("categoryFilter");
    const historyTable = document.getElementById("historyTable");
    const visibleCount = document.getElementById("visibleCount");
    const noResults = document.getElementById("noHistoryResults");
    const resetButton = document.getElementById("resetHistoryFilters");

    if (historyTable) {

        const rows = historyTable.querySelectorAll("tbody tr");

        function filterHistory() {

            const searchValue = searchInput
                ? searchInput.value.trim().toLowerCase()
                : "";

            const selectedRisk = riskFilter
                ? riskFilter.value.toLowerCase()
                : "";

            const selectedCategory = categoryFilter
                ? categoryFilter.value.toLowerCase()
                : "";

            let visibleRows = 0;

            rows.forEach(function (row) {

                const rowText = row.textContent.toLowerCase();
                const rowRisk = row.dataset.risk || "";
                const rowCategory = row.dataset.category || "";

                const matchesSearch = rowText.includes(searchValue);

                const matchesRisk =
                    !selectedRisk || rowRisk === selectedRisk;

                const matchesCategory =
                    !selectedCategory || rowCategory === selectedCategory;

                const showRow =
                    matchesSearch && matchesRisk && matchesCategory;

                row.style.display = showRow ? "" : "none";

                if (showRow) {
                    visibleRows++;
                }
            });

            if (visibleCount) {
                visibleCount.textContent = visibleRows;
            }

            if (noResults) {
                noResults.hidden = visibleRows !== 0;
            }

            historyTable.style.display =
                visibleRows === 0 ? "none" : "";
        }

        if (searchInput) {
            searchInput.addEventListener("input", filterHistory);
        }

        if (riskFilter) {
            riskFilter.addEventListener("change", filterHistory);
        }

        if (categoryFilter) {
            categoryFilter.addEventListener("change", filterHistory);
        }

        if (resetButton) {

            resetButton.addEventListener("click", function () {

                if (searchInput) searchInput.value = "";
                if (riskFilter) riskFilter.value = "";
                if (categoryFilter) categoryFilter.value = "";

                filterHistory();
            });
        }
    }


    // ==========================================
    // 11. AUTOMATICALLY DISMISS FLASH MESSAGES
    // ==========================================

    const flashMessages = document.querySelectorAll(".flash-message");

    flashMessages.forEach(function (message) {

        setTimeout(function () {

            message.style.transition = "opacity 0.5s";
            message.style.opacity = "0";

            setTimeout(function () {
                message.remove();
            }, 500);

        }, 5000);
    });

});
