document.addEventListener("DOMContentLoaded", () => {
  const passwordInput = document.getElementById("passwordInput");
  const toggleBtn = document.getElementById("toggleVisibilityBtn");
  const analyzeBtn = document.getElementById("analyzeBtn");
  const clearBtn = document.getElementById("clearBtn");
  const loadingSpinner = document.getElementById("loadingSpinner");
  const errorBanner = document.getElementById("errorBanner");
  const resultSection = document.getElementById("resultSection");
  const statusBadge = document.getElementById("modelStatusBadge");

  const strengthLabel = document.getElementById("strengthLabel");
  const confidenceBox = document.getElementById("confidenceBox");
  const confidenceValue = document.getElementById("confidenceValue");
  const strengthBar = document.getElementById("strengthBar");
  const probabilityRow = document.getElementById("probabilityRow");

  const statLength = document.getElementById("statLength");
  const statLower = document.getElementById("statLower");
  const statUpper = document.getElementById("statUpper");
  const statDigits = document.getElementById("statDigits");
  const statSpecial = document.getElementById("statSpecial");

  const featClasses = document.getElementById("featClasses");
  const featUnique = document.getElementById("featUnique");
  const featUniqueRatio = document.getElementById("featUniqueRatio");
  const featEntropy = document.getElementById("featEntropy");
  const featRepeat = document.getElementById("featRepeat");
  const featSequential = document.getElementById("featSequential");
  const modelMetaNote = document.getElementById("modelMetaNote");

  async function checkBackendHealth() {
    try {
      const resp = await fetch("/health");
      const data = await resp.json();
      if (resp.ok && data.model_loaded) {
        statusBadge.textContent = `Model Ready: ${data.model_name} (${data.trained_in || "Google Colab"})`;
        statusBadge.className = "badge ok";
      } else {
        statusBadge.textContent = "Model Not Loaded — Check Backend";
        statusBadge.className = "badge error";
      }
    } catch {
      statusBadge.textContent = "Backend Unreachable";
      statusBadge.className = "badge error";
    }
  }

  function showError(message) {
    errorBanner.textContent = message;
    errorBanner.classList.remove("hidden");
  }

  function clearError() {
    errorBanner.textContent = "";
    errorBanner.classList.add("hidden");
  }

  function setLoading(isLoading) {
    analyzeBtn.disabled = isLoading;
    loadingSpinner.classList.toggle("hidden", !isLoading);
  }

  function renderPrediction(data) {
    const label = data.label || "Unknown";
    const key = label.toLowerCase();

    strengthLabel.textContent = label;
    strengthLabel.className = `strength-label ${key}`;

    strengthBar.className = `progress-fill ${key}`;
    if (key === "weak") {
      strengthBar.style.width = "33%";
    } else if (key === "medium") {
      strengthBar.style.width = "66%";
    } else if (key === "strong") {
      strengthBar.style.width = "100%";
    } else {
      strengthBar.style.width = "0%";
    }

    if (typeof data.confidence === "number") {
      confidenceBox.classList.remove("hidden");
      confidenceValue.textContent = `${(data.confidence * 100).toFixed(1)}%`;
    } else {
      confidenceBox.classList.add("hidden");
    }

    probabilityRow.innerHTML = "";
    if (data.probabilities) {
      for (const [cls, prob] of Object.entries(data.probabilities)) {
        const pill = document.createElement("span");
        pill.className = "prob-pill";
        pill.textContent = `${cls}: ${(prob * 100).toFixed(1)}%`;
        probabilityRow.appendChild(pill);
      }
    }

    const counts = data.counts || {};
    statLength.textContent = counts.length ?? 0;
    statLower.textContent = counts.lowercase ?? 0;
    statUpper.textContent = counts.uppercase ?? 0;
    statDigits.textContent = counts.numerical ?? 0;
    statSpecial.textContent = counts.special ?? 0;

    const f = data.features || {};
    featClasses.textContent = `${f.char_class_count ?? 0} / 4`;
    featUnique.textContent = f.unique_char_count ?? 0;
    featUniqueRatio.textContent = Number(f.unique_char_ratio ?? 0).toFixed(2);
    featEntropy.textContent = `${Number(f.entropy ?? 0).toFixed(2)} bits`;
    featRepeat.textContent = f.longest_repeat_run ?? 0;
    featSequential.textContent = f.sequential_pattern_count ?? 0;

    if (data.model_info && data.model_info.model_name) {
      modelMetaNote.textContent = `Predicted by ${data.model_info.model_name} (trained in ${data.model_info.trained_in || "Google Colab"}). Predictions reflect patterns learned from the labeled dataset and should be paired with password best practices.`;
    }

    resultSection.classList.remove("hidden");
  }

  async function analyzePassword() {
    clearError();
    const password = passwordInput.value;
    if (!password) {
      showError("Please enter a password before clicking Analyze Strength.");
      resultSection.classList.add("hidden");
      return;
    }

    setLoading(true);
    try {
      const response = await fetch("/predict", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ password }),
      });

      const data = await response.json();
      if (!response.ok) {
        showError(data.error || "Prediction request failed.");
        resultSection.classList.add("hidden");
        return;
      }

      renderPrediction(data);
    } catch {
      showError("Unable to reach the Flask backend. Ensure the server is running.");
      resultSection.classList.add("hidden");
    } finally {
      setLoading(false);
    }
  }

  toggleBtn.addEventListener("click", () => {
    const isHidden = passwordInput.type === "password";
    passwordInput.type = isHidden ? "text" : "password";
    toggleBtn.textContent = isHidden ? "Hide" : "Show";
    toggleBtn.setAttribute("aria-label", isHidden ? "Hide password" : "Show password");
  });

  analyzeBtn.addEventListener("click", analyzePassword);

  passwordInput.addEventListener("keydown", (event) => {
    if (event.key === "Enter") {
      event.preventDefault();
      analyzePassword();
    }
  });

  clearBtn.addEventListener("click", () => {
    passwordInput.value = "";
    passwordInput.type = "password";
    toggleBtn.textContent = "Show";
    clearError();
    resultSection.classList.add("hidden");
    passwordInput.focus();
  });

  checkBackendHealth();
});
