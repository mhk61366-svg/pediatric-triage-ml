// Same-origin by default; set to "http://127.0.0.1:8000" if served elsewhere.
// When opened through VS Code Live Server (port 5500), call the API on port 8000.
const API_BASE = location.port === "5500" ? "http://127.0.0.1:8000" : "";

let currentSchema = null;

// Catalog of project figures located in results/figures/
const PROJECT_FIGURES = [
  {
    file: "eval_cm_final_test.png",
    category: "eval",
    title: "Final Test Set Confusion Matrix",
    description: "Out-of-sample classification performance across High, Moderate, and Low pediatric triage risk tiers."
  },
  {
    file: "eval_pr_high.png",
    category: "eval",
    title: "Precision-Recall Curve (High Risk Class)",
    description: "Sensitivity vs. positive predictive value trade-off for identifying high-acuity pediatric cases."
  },
  {
    file: "eval_global_importance.png",
    category: "eval",
    title: "Global Feature Importance",
    description: "Top clinical symptoms and patient history predictors driving overall triage model decisions."
  },
  {
    file: "eval_cm_lr.png",
    category: "eval",
    title: "Logistic Regression Validation Matrix",
    description: "Cross-validation confusion matrix for the calibrated baseline Logistic Regression classifier."
  },
  {
    file: "eval_cm_rf.png",
    category: "eval",
    title: "Random Forest Validation Matrix",
    description: "Cross-validation confusion matrix for the ensemble Random Forest model."
  },
  {
    file: "eval_cm_svm.png",
    category: "eval",
    title: "Support Vector Machine Validation Matrix",
    description: "Cross-validation confusion matrix for the SVM classifier across risk strata."
  },
  {
    file: "eda_high_risk_rate_by_age_sex.png",
    category: "eda",
    title: "High-Risk Rate by Age & Sex",
    description: "Demographic stratification showing high-acuity triage prevalence across pediatric age groups and sex."
  },
  {
    file: "eda_high_risk_vs_other_top15_evidences.png",
    category: "eda",
    title: "Top 15 Evidences: High Risk vs. Other",
    description: "Comparison of clinical finding frequencies between high-risk cases and moderate/low-risk presentations."
  },
  {
    file: "eda_rare_high_risk_age_heatmap.png",
    category: "eda",
    title: "Rare High-Risk Findings by Age Heatmap",
    description: "Age-specific concentration of low-prevalence, high-acuity clinical red flags."
  },
  {
    file: "eda_top20_evidences.png",
    category: "eda",
    title: "Top 20 Clinical Evidences in Cohort",
    description: "Most frequently recorded symptoms and antecedent history indicators across the dataset."
  }
];

document.addEventListener("DOMContentLoaded", () => {
  const form = document.getElementById("triage-form");
  const resetBtn = document.getElementById("reset-btn");

  form.addEventListener("submit", submitForm);
  resetBtn.addEventListener("click", resetForm);

  initNavigation();
  renderAnalytics("all");
  loadSchema();
});

/**
 * Initializes top navigation tabs, analytics filter chips, and lightbox modal controls.
 */
function initNavigation() {
  const tabTriage = document.getElementById("tab-triage");
  const tabAnalytics = document.getElementById("tab-analytics");
  const panelTriage = document.getElementById("panel-triage");
  const panelAnalytics = document.getElementById("panel-analytics");

  function switchTab(target) {
    const isTriage = target === "triage";
    tabTriage.classList.toggle("active", isTriage);
    tabTriage.setAttribute("aria-selected", String(isTriage));
    panelTriage.classList.toggle("hidden", !isTriage);

    tabAnalytics.classList.toggle("active", !isTriage);
    tabAnalytics.setAttribute("aria-selected", String(!isTriage));
    panelAnalytics.classList.toggle("hidden", isTriage);
  }

  tabTriage.addEventListener("click", () => switchTab("triage"));
  tabAnalytics.addEventListener("click", () => switchTab("analytics"));

  document.querySelectorAll(".filter-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      document.querySelectorAll(".filter-chip").forEach((c) => c.classList.remove("active"));
      chip.classList.add("active");
      renderAnalytics(chip.dataset.filter);
    });
  });

  const modal = document.getElementById("figure-modal");
  const closeBtn = document.getElementById("modal-close");

  closeBtn.addEventListener("click", closeFigureModal);
  modal.addEventListener("click", (e) => {
    if (e.target === modal) {
      closeFigureModal();
    }
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !modal.classList.contains("hidden")) {
      closeFigureModal();
    }
  });
}

/**
 * Renders the EDA & Model Evaluation figure cards inside the Analytics tab.
 */
function renderAnalytics(filter) {
  const grid = document.getElementById("figures-grid");
  grid.replaceChildren();

  const items = filter === "all"
    ? PROJECT_FIGURES
    : PROJECT_FIGURES.filter((item) => item.category === filter);

  items.forEach((fig, idx) => {
    const card = document.createElement("button");
    card.type = "button";
    card.className = "figure-card";
    card.style.animationDelay = `${idx * 0.04}s`;

    const thumbWrap = document.createElement("div");
    thumbWrap.className = "figure-thumb-wrap";

    const img = document.createElement("img");
    const imgSrc = `${API_BASE}/figures/${fig.file}`;
    img.src = imgSrc;
    img.alt = fig.title;
    img.loading = "lazy";
    img.addEventListener("error", () => {
      img.remove();
      const fallback = document.createElement("p");
      fallback.className = "figure-missing";
      fallback.textContent = `Figure "${fig.file}" not found. Mount results/figures at /figures on the backend.`;
      thumbWrap.appendChild(fallback);
    });

    const zoomHint = document.createElement("span");
    zoomHint.className = "figure-zoom-hint";
    zoomHint.textContent = "Click to enlarge";

    thumbWrap.appendChild(img);
    thumbWrap.appendChild(zoomHint);

    const body = document.createElement("div");
    body.className = "figure-body";

    const tag = document.createElement("span");
    tag.className = `figure-tag ${fig.category === "eval" ? "tag-eval" : "tag-eda"}`;
    tag.textContent = fig.category === "eval" ? "Model Evaluation" : "Exploratory Analysis";

    const title = document.createElement("h3");
    title.className = "figure-title";
    title.textContent = fig.title;

    const desc = document.createElement("p");
    desc.className = "figure-caption";
    desc.textContent = fig.description;

    body.appendChild(tag);
    body.appendChild(title);
    body.appendChild(desc);

    card.appendChild(thumbWrap);
    card.appendChild(body);
    card.addEventListener("click", () => openFigureModal(fig, imgSrc));

    grid.appendChild(card);
  });
}

/**
 * Opens the full-screen preview modal for an analytics figure.
 */
function openFigureModal(fig, imgSrc) {
  const modal = document.getElementById("figure-modal");
  const modalImg = document.getElementById("modal-img");
  const modalTitle = document.getElementById("modal-title");
  const modalDesc = document.getElementById("modal-desc");
  const modalCat = document.getElementById("modal-category");

  modalImg.src = imgSrc;
  modalImg.alt = fig.title;
  modalTitle.textContent = fig.title;
  modalDesc.textContent = fig.description;
  modalCat.className = `figure-tag ${fig.category === "eval" ? "tag-eval" : "tag-eda"}`;
  modalCat.textContent = fig.category === "eval" ? "Model Evaluation" : "Exploratory Analysis";

  modal.classList.remove("hidden");
  document.getElementById("modal-close").focus();
}

/**
 * Closes the analytics figure preview modal.
 */
function closeFigureModal() {
  const modal = document.getElementById("figure-modal");
  modal.classList.add("hidden");
  document.getElementById("modal-img").src = "";
}

/**
 * Fetches the triage form schema from GET /schema and initializes the UI.
 */
async function loadSchema() {
  try {
    const response = await fetch(`${API_BASE}/schema`);
    if (!response.ok) {
      showError([`Failed to load schema (HTTP ${response.status}).`]);
      return;
    }

    const schema = await response.json();
    currentSchema = schema;
    renderForm(schema);
  } catch (err) {
    showError(["Cannot reach the server"]);
  }
}

/**
 * Renders demographics, symptoms, and history sections from the schema.
 */
function renderForm(schema) {
  const disclaimerEl = document.getElementById("schema-disclaimer");
  disclaimerEl.textContent = schema.disclaimer || "";

  // Configure Age input constraints
  const ageInput = document.getElementById("patient-age");
  if (schema.age) {
    if (typeof schema.age.min === "number") {
      ageInput.min = String(schema.age.min);
    }
    if (typeof schema.age.max === "number") {
      ageInput.max = String(schema.age.max);
    }
  }

  // Render Sex radio buttons
  const sexContainer = document.getElementById("sex-options");
  sexContainer.replaceChildren();
  (schema.sex || []).forEach((sexValue) => {
    const id = `sex-${sexValue}`;
    const label = document.createElement("label");
    label.className = "choice-label";
    label.setAttribute("for", id);

    const radio = document.createElement("input");
    radio.type = "radio";
    radio.id = id;
    radio.name = "sex";
    radio.value = sexValue;
    radio.required = true;

    const text = document.createElement("span");
    text.textContent = sexValue;

    label.appendChild(radio);
    label.appendChild(text);
    sexContainer.appendChild(label);
  });

  // Render dynamic fields grouped by is_antecedent
  const symptomsContainer = document.getElementById("symptoms-fields");
  const historyContainer = document.getElementById("history-fields");
  symptomsContainer.replaceChildren();
  historyContainer.replaceChildren();

  (schema.fields || []).forEach((field) => {
    const fieldEl = renderField(field);
    if (field.is_antecedent) {
      historyContainer.appendChild(fieldEl);
    } else {
      symptomsContainer.appendChild(fieldEl);
    }
  });

  updateVisibility();
}

/**
 * Builds and returns the DOM element for a single schema field.
 */
function renderField(field) {
  const isGroup = field.kind === "multi_choice";
  const wrapper = document.createElement(isGroup ? "fieldset" : "div");
  wrapper.className = "field-block";
  if (field.parent) {
    wrapper.classList.add("is-child");
    wrapper.dataset.parent = field.parent;
  }
  wrapper.dataset.code = field.code;
  wrapper.dataset.kind = field.kind;

  if (field.kind === "binary") {
    const inputId = `field-${field.code}`;
    const label = document.createElement("label");
    label.className = "choice-label";
    label.setAttribute("for", inputId);

    const checkbox = document.createElement("input");
    checkbox.type = "checkbox";
    checkbox.id = inputId;
    checkbox.name = field.code;
    checkbox.addEventListener("change", updateVisibility);

    const span = document.createElement("span");
    span.textContent = field.question;

    label.appendChild(checkbox);
    label.appendChild(span);
    wrapper.appendChild(label);
    return wrapper;
  }

  if (field.kind === "single_choice") {
    const inputId = `field-${field.code}`;
    const label = document.createElement("label");
    label.setAttribute("for", inputId);
    label.textContent = field.question;

    const select = document.createElement("select");
    select.id = inputId;
    select.name = field.code;

    const blankOpt = document.createElement("option");
    blankOpt.value = "";
    blankOpt.textContent = "Not answered";
    select.appendChild(blankOpt);

    (field.options || []).forEach((opt) => {
      const optionEl = document.createElement("option");
      optionEl.value = opt.value;
      optionEl.textContent = opt.label;
      select.appendChild(optionEl);
    });

    wrapper.appendChild(label);
    wrapper.appendChild(select);
    return wrapper;
  }

  if (field.kind === "multi_choice") {
    wrapper.classList.add("checkbox-group-fieldset");
    const legend = document.createElement("legend");
    legend.textContent = field.question;
    wrapper.appendChild(legend);

    const group = document.createElement("div");
    group.className = "checkbox-group";

    (field.options || []).forEach((opt) => {
      const optId = `field-${field.code}-${opt.value}`;
      const label = document.createElement("label");
      label.className = "choice-label";
      label.setAttribute("for", optId);

      const checkbox = document.createElement("input");
      checkbox.type = "checkbox";
      checkbox.id = optId;
      checkbox.name = field.code;
      checkbox.value = opt.value;

      const span = document.createElement("span");
      span.textContent = opt.label;

      label.appendChild(checkbox);
      label.appendChild(span);
      group.appendChild(label);
    });

    wrapper.appendChild(group);
    return wrapper;
  }

  if (field.kind === "scale") {
    const inputId = `field-${field.code}`;
    const label = document.createElement("label");
    label.setAttribute("for", inputId);
    label.textContent = field.question;

    const select = document.createElement("select");
    select.id = inputId;
    select.name = field.code;

    const blankOpt = document.createElement("option");
    blankOpt.value = "";
    blankOpt.textContent = "Not answered";
    select.appendChild(blankOpt);

    const min = typeof field.min === "number" ? field.min : 0;
    const max = typeof field.max === "number" ? field.max : 10;
    for (let i = min; i <= max; i += 1) {
      const optionEl = document.createElement("option");
      optionEl.value = String(i);
      optionEl.textContent = String(i);
      select.appendChild(optionEl);
    }

    wrapper.appendChild(label);
    wrapper.appendChild(select);
    return wrapper;
  }

  return wrapper;
}

/**
 * Shows child fields when their parent checkbox is checked; hides and clears them otherwise.
 */
function updateVisibility() {
  const childBlocks = document.querySelectorAll(".field-block[data-parent]");
  let changed = true;

  // Iterate until cascading parent-child states stabilize
  while (changed) {
    changed = false;
    childBlocks.forEach((block) => {
      const parentCode = block.dataset.parent;
      const parentBlock = document.querySelector(`.field-block[data-code="${CSS.escape(parentCode)}"]`);
      const parentInput = parentBlock ? parentBlock.querySelector('input[type="checkbox"]') : null;
      const isParentActive = Boolean(parentInput && parentInput.checked && !parentBlock.classList.contains("hidden"));

      if (isParentActive) {
        if (block.classList.contains("hidden")) {
          block.classList.remove("hidden");
          changed = true;
        }
      } else {
        if (!block.classList.contains("hidden")) {
          block.classList.add("hidden");
          changed = true;
        }
        // Clear any answers inside hidden child fields
        block.querySelectorAll('input[type="checkbox"]').forEach((cb) => {
          if (cb.checked) {
            cb.checked = false;
            changed = true;
          }
        });
        block.querySelectorAll("select").forEach((sel) => {
          if (sel.value !== "") {
            sel.value = "";
            changed = true;
          }
        });
      }
    });
  }
}

/**
 * Collects age, sex, and only answered dynamic fields into the API payload format.
 */
function collectAnswers() {
  const ageRaw = document.getElementById("patient-age").value.trim();
  const age = ageRaw === "" ? null : Number(ageRaw);

  const selectedSex = document.querySelector('input[name="sex"]:checked');
  const sex = selectedSex ? selectedSex.value : null;

  const answers = {};
  const blocks = document.querySelectorAll(".field-block[data-code]");

  blocks.forEach((block) => {
    if (block.classList.contains("hidden")) {
      return;
    }

    const code = block.dataset.code;
    const kind = block.dataset.kind;

    if (kind === "binary") {
      const checkbox = block.querySelector('input[type="checkbox"]');
      if (checkbox && checkbox.checked) {
        answers[code] = true;
      }
    } else if (kind === "single_choice") {
      const select = block.querySelector("select");
      if (select && select.value !== "") {
        answers[code] = select.value;
      }
    } else if (kind === "multi_choice") {
      const checkedBoxes = Array.from(block.querySelectorAll('input[type="checkbox"]:checked'));
      if (checkedBoxes.length > 0) {
        answers[code] = checkedBoxes.map((cb) => cb.value);
      }
    } else if (kind === "scale") {
      const select = block.querySelector("select");
      if (select && select.value !== "") {
        answers[code] = parseInt(select.value, 10);
      }
    }
  });

  return { age, sex, answers };
}

/**
 * Submits the form payload to POST /predict and handles loading, validation, and network errors.
 */
async function submitForm(event) {
  event.preventDefault();
  clearError();

  const submitBtn = document.getElementById("submit-btn");
  submitBtn.disabled = true;
  submitBtn.textContent = "Assessing...";

  try {
    const payload = collectAnswers();
    const response = await fetch(`${API_BASE}/predict`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json"
      },
      body: JSON.stringify(payload)
    });

    if (response.status === 422) {
      const errData = await response.json();
      const messages = Array.isArray(errData.detail)
        ? errData.detail.map((item) => item.msg || "Validation error")
        : ["Invalid form input."];
      showError(messages);
      return;
    }

    if (!response.ok) {
      showError([`Server error (HTTP ${response.status}). Please try again.`]);
      return;
    }

    const result = await response.json();
    renderResult(result);
  } catch (err) {
    showError(["Cannot reach the server"]);
  } finally {
    submitBtn.disabled = false;
    submitBtn.textContent = "Assess risk";
  }
}

function formatPercent(p) {
  return p >= 0.995 ? ">99%" : p < 0.005 ? "<1%" : Math.round(p * 100) + "%";
}

/**
 * Renders the risk badge, confidence bar, probabilities, top features, and metadata.
 */
function renderResult(data) {
  const resultArea = document.getElementById("result-area");
  resultArea.replaceChildren();

  const container = document.createElement("div");
  container.className = "result-reveal";

  const category = String(data.risk_category || "Unknown");
  const normalized = category.toLowerCase();

  // Risk badge with non-color cues (icon + text)
  const badge = document.createElement("div");
  badge.className = "risk-badge";

  const icon = document.createElement("span");
  icon.className = "risk-badge-icon";
  icon.setAttribute("aria-hidden", "true");

  if (normalized === "high") {
    badge.classList.add("risk-high");
    icon.textContent = "▲";
  } else if (normalized === "moderate") {
    badge.classList.add("risk-moderate");
    icon.textContent = "◆";
  } else {
    badge.classList.add("risk-low");
    icon.textContent = "●";
  }

  const badgeText = document.createElement("span");
  badgeText.textContent = `${category} Risk`;

  badge.appendChild(icon);
  badge.appendChild(badgeText);
  container.appendChild(badge);

  if (normalized === "high") {
    const priorityNote = document.createElement("div");
    priorityNote.className = "priority-callout";
    priorityNote.textContent = "Prioritise for clinician review.";
    container.appendChild(priorityNote);
  }

  // Confidence bar
  const confidence = Number(data.confidence) || 0;
  const confidencePct = Math.round(confidence * 100);
  const confBlock = document.createElement("div");
  confBlock.className = "result-block";

  const confHeader = document.createElement("div");
  confHeader.className = "confidence-row";
  const confLabel = document.createElement("span");
  confLabel.textContent = "Model Confidence";
  const confVal = document.createElement("span");
  confVal.textContent = formatPercent(confidence);
  confHeader.appendChild(confLabel);
  confHeader.appendChild(confVal);

  const track = document.createElement("div");
  track.className = "progress-track";
  track.setAttribute("role", "progressbar");
  track.setAttribute("aria-valuenow", String(confidencePct));
  track.setAttribute("aria-valuemin", "0");
  track.setAttribute("aria-valuemax", "100");
  track.setAttribute("aria-label", "Model confidence");

  const fill = document.createElement("div");
  fill.className = "progress-fill";
  track.appendChild(fill);

  confBlock.appendChild(confHeader);
  confBlock.appendChild(track);
  container.appendChild(confBlock);

  // Trigger smooth bar fill animation after paint
  requestAnimationFrame(() => {
    fill.style.width = `${Math.max(0, Math.min(100, confidence * 100))}%`;
  });

  // Class probabilities
  const probs = data.probabilities || {};
  const probBlock = document.createElement("div");
  probBlock.className = "result-block";

  const probHeading = document.createElement("h3");
  probHeading.textContent = "Risk Probabilities";
  probBlock.appendChild(probHeading);

  const probList = document.createElement("ul");
  probList.className = "prob-list";

  ["High", "Moderate", "Low"].forEach((level) => {
    const li = document.createElement("li");
    li.className = "prob-item";

    const lbl = document.createElement("span");
    lbl.className = "prob-label";
    lbl.textContent = level;

    const val = document.createElement("span");
    val.className = "prob-value";
    const probability = Number(probs[level]) || 0;
    val.textContent = formatPercent(probability);

    li.appendChild(lbl);
    li.appendChild(val);
    probList.appendChild(li);
  });

  probBlock.appendChild(probList);
  container.appendChild(probBlock);

  // Main factors (feature names only)
  const features = Array.isArray(data.top_features) ? data.top_features : [];
  if (features.length > 0) {
    const factorsBlock = document.createElement("div");
    factorsBlock.className = "result-block";

    const factorsHeading = document.createElement("h3");
    factorsHeading.textContent = "Main factors";
    factorsBlock.appendChild(factorsHeading);

    const ul = document.createElement("ul");
    ul.className = "factors-list";

    features.forEach((item) => {
      const li = document.createElement("li");
      li.textContent = item.feature || "";
      ul.appendChild(li);
    });

    factorsBlock.appendChild(ul);
    container.appendChild(factorsBlock);
  }

  // Response disclaimer
  if (data.disclaimer) {
    const disc = document.createElement("p");
    disc.className = "result-disclaimer";
    disc.textContent = data.disclaimer;
    container.appendChild(disc);
  }

  // Latency and model version metadata
  const meta = document.createElement("p");
  meta.className = "result-meta";
  const latency = typeof data.latency_ms === "number" ? `${data.latency_ms.toFixed(1)} ms` : "N/A";
  const version = data.model_version || "unknown";
  meta.textContent = `Latency: ${latency} | Model: ${version}`;
  container.appendChild(meta);

  resultArea.appendChild(container);
}

/**
 * Displays a list of error messages in the accessible alert banner.
 */
function showError(messages) {
  const errorBox = document.getElementById("error-box");
  errorBox.replaceChildren();

  const title = document.createElement("p");
  title.className = "error-box-title";
  title.textContent = "Unable to complete assessment:";
  errorBox.appendChild(title);

  const list = document.createElement("ul");
  messages.forEach((msg) => {
    const li = document.createElement("li");
    li.textContent = msg;
    list.appendChild(li);
  });

  errorBox.appendChild(list);
  errorBox.classList.remove("hidden");
  errorBox.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

/**
 * Hides and clears the error banner.
 */
function clearError() {
  const errorBox = document.getElementById("error-box");
  errorBox.replaceChildren();
  errorBox.classList.add("hidden");
}

/**
 * Resets all form inputs, collapses dependent child fields, and clears errors and results.
 */
function resetForm() {
  const form = document.getElementById("triage-form");
  form.reset();
  updateVisibility();
  clearError();

  const resultArea = document.getElementById("result-area");
  resultArea.replaceChildren();

  const emptyState = document.createElement("div");
  emptyState.className = "empty-state";

  const placeholder = document.createElement("p");
  placeholder.className = "placeholder-text";
  placeholder.textContent = "Submit the assessment form to view risk stratification and contributing factors.";

  emptyState.appendChild(placeholder);
  resultArea.appendChild(emptyState);
}