/**
 * Pure Vanilla JavaScript Frontend Controller for Password Strength Checker.
 * Connects to the pure-Python backend via fetch('/health') and fetch('/predict').
 * Zero external frameworks; zero hardcoded strength rules.
 */

document.addEventListener("DOMContentLoaded", () => {
  const modelSubtitle = document.getElementById("modelSubtitle");
  const form = document.getElementById("passwordForm");
  const passwordInput = document.getElementById("passwordInput");
  const toggleBtn = document.getElementById("toggleVisibilityBtn");
  const analyzeBtn = document.getElementById("analyzeBtn");
  const clearBtn = document.getElementById("clearBtn");
  const errorAlert = document.getElementById("errorAlert");
  const resultSection = document.getElementById("resultSection");

  const strengthText = document.getElementById("strengthText");
  const confidenceBadge = document.getElementById("confidenceBadge");
  const progressTrack = document.getElementById("progressTrack");
  const strengthBar = document.getElementById("strengthBar");
  const probabilitiesRow = document.getElementById("probabilitiesRow");
  const probWeak = document.getElementById("probWeak");
  const probMedium = document.getElementById("probMedium");
  const probStrong = document.getElementById("probStrong");

  const featLength = document.getElementById("featLength");
  const featUnique = document.getElementById("featUnique");
  const featDiversity = document.getElementById("featDiversity");
  const featEntropy = document.getElementById("featEntropy");

  const checkLower = document.getElementById("checkLower");
  const checkUpper = document.getElementById("checkUpper");
  const checkNumbers = document.getElementById("checkNumbers");
  const checkSpecial = document.getElementById("checkSpecial");
  const checkPattern = document.getElementById("checkPattern");
  const checkRepeat = document.getElementById("checkRepeat");

  const recommendationsBox = document.getElementById("recommendationsBox");
  const recommendationsList = document.getElementById("recommendationsList");

  // Load trained model metadata dynamically from pure-Python backend
  fetch("/health")
    .then((res) => (res.ok ? res.json() : null))
    .then((data) => {
      if (data && data.model && data.model.best_model_name) {
        const rows = data.model.dataset_total_rows
          ? ` (${Number(data.model.dataset_total_rows).toLocaleString()} training samples)`
          : "";
        modelSubtitle.innerHTML =
          `Real-time password strength classification powered by a pure-Python ` +
          `<strong>${data.model.best_model_name}</strong> model${rows}`;
      }
    })
    .catch(() => {});

  function showError(message) {
    errorAlert.textContent = message;
    errorAlert.classList.remove("hidden");
  }

  function clearError() {
    errorAlert.textContent = "";
    errorAlert.classList.add("hidden");
  }

  function setPill(el, passed, label) {
    el.classList.remove("pass", "fail");
    el.classList.add(passed ? "pass" : "fail");
    el.textContent = `${passed ? "✓" : "✗"} ${label}`;
  }

  toggleBtn.addEventListener("click", () => {
    const isHidden = passwordInput.type === "password";
    passwordInput.type = isHidden ? "text" : "password";
    toggleBtn.textContent = isHidden ? "Hide" : "Show";
    toggleBtn.setAttribute("aria-label", isHidden ? "Hide password" : "Show password");
  });

  clearBtn.addEventListener("click", () => {
    passwordInput.value = "";
    passwordInput.type = "password";
    toggleBtn.textContent = "Show";
    toggleBtn.setAttribute("aria-label", "Show password");
    clearError();
    resultSection.classList.add("hidden");
    passwordInput.focus();
  });

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    clearError();

    const password = passwordInput.value;
    if (!password) {
      showError("Please enter a password before clicking Analyze.");
      resultSection.classList.add("hidden");
      return;
    }

    analyzeBtn.disabled = true;
    analyzeBtn.textContent = "Analyzing...";

    try {
      const response = await fetch("/predict", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "Accept": "application/json",
        },
        body: JSON.stringify({ password }),
      });

      const payload = await response.json();

      if (!response.ok) {
        showError(payload.error || "Unable to analyze password. Please try again.");
        resultSection.classList.add("hidden");
        return;
      }

      renderResult(payload);
    } catch (_err) {
      showError("Could not connect to the Python backend. Make sure 'python app.py' is running.");
      resultSection.classList.add("hidden");
    } finally {
      analyzeBtn.disabled = false;
      analyzeBtn.textContent = "Analyze Password";
    }
  });

  function renderResult(data) {
    const strength = (data.strength || "Unknown").toLowerCase();
    strengthText.textContent = data.strength;
    strengthText.className = `strength-text ${strength}`;

    strengthBar.className = `progress-fill ${strength}`;
    const ariaVal = strength === "strong" ? 100 : strength === "medium" ? 66 : 33;
    progressTrack.setAttribute("aria-valuenow", String(ariaVal));

    if (typeof data.confidence === "number") {
      confidenceBadge.textContent = `Model Confidence: ${(data.confidence * 100).toFixed(1)}%`;
      confidenceBadge.classList.remove("hidden");
    } else {
      confidenceBadge.classList.add("hidden");
    }

    if (data.probabilities) {
      probWeak.textContent = `${((data.probabilities.Weak || 0) * 100).toFixed(1)}%`;
      probMedium.textContent = `${((data.probabilities.Medium || 0) * 100).toFixed(1)}%`;
      probStrong.textContent = `${((data.probabilities.Strong || 0) * 100).toFixed(1)}%`;
      probabilitiesRow.classList.remove("hidden");
    } else {
      probabilitiesRow.classList.add("hidden");
    }

    const f = data.features || {};
    featLength.textContent = String(f.length ?? 0);
    featUnique.textContent = String(f.unique_characters ?? 0);
    featDiversity.textContent = `${Math.round((f.character_diversity ?? 0) * 100)}%`;
    featEntropy.textContent = `${(f.shannon_entropy_bits ?? 0).toFixed(1)} bits`;

    setPill(checkLower, Boolean(f.has_lowercase), "Lowercase Letters (a-z)");
    setPill(checkUpper, Boolean(f.has_uppercase), "Uppercase Letters (A-Z)");
    setPill(checkNumbers, Boolean(f.has_numbers), "Numeric Digits (0-9)");
    setPill(checkSpecial, Boolean(f.has_special_characters), "Special Characters (!@#$...)");
    setPill(checkPattern, !Boolean(f.has_common_pattern), "No Common Sequences");
    setPill(checkRepeat, (f.max_consecutive_repeats ?? 0) < 3, "Low Character Repetition");

    recommendationsList.innerHTML = "";
    if (Array.isArray(data.recommendations) && data.recommendations.length > 0) {
      data.recommendations.forEach((tip) => {
        const li = document.createElement("li");
        li.textContent = tip;
        recommendationsList.appendChild(li);
      });
      recommendationsBox.classList.remove("hidden");
    } else {
      recommendationsBox.classList.add("hidden");
    }

    resultSection.classList.remove("hidden");
  }
});
