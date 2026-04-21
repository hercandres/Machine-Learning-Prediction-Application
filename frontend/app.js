const API = "http://127.0.0.1:8000";

const dropZone = document.getElementById("dropZone");
const imageInput = document.getElementById("imageInput");
const preview = document.getElementById("preview");
const analyzeBtn = document.getElementById("analyzeBtn");
const resultSection = document.getElementById("resultSection");
const topResult = document.getElementById("topResult");
const confidenceBar = document.getElementById("confidenceBar");
const confidenceText = document.getElementById("confidenceText");
const top3List = document.getElementById("top3List");
const loadingOverlay = document.getElementById("loadingOverlay");

let currentBase64 = null;

dropZone.addEventListener("dragover", e => { e.preventDefault(); dropZone.classList.add("dragover"); });
dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragover"));
dropZone.addEventListener("drop", e => {
    e.preventDefault();
    dropZone.classList.remove("dragover");
    const file = e.dataTransfer.files[0];
    if (file && file.type.startsWith("image/")) loadFile(file);
});
dropZone.addEventListener("click", () => imageInput.click());
imageInput.addEventListener("change", () => { if (imageInput.files[0]) loadFile(imageInput.files[0]); });

function loadFile(file) {
    const reader = new FileReader();
    reader.onload = function () {
        currentBase64 = reader.result;
        preview.src = currentBase64;
        preview.style.display = "block";
        dropZone.querySelector(".drop-text").style.display = "none";
        analyzeBtn.disabled = false;
        resultSection.style.display = "none";
    };
    reader.readAsDataURL(file);
}

analyzeBtn.addEventListener("click", async () => {
    if (!currentBase64) return;
    loadingOverlay.style.display = "flex";
    analyzeBtn.disabled = true;
    resultSection.style.display = "none";

    try {
        const response = await fetch(`${API}/identify-food`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ image_base64: currentBase64 })
        });
        const data = await response.json();

        topResult.textContent = data.top_result;
        confidenceText.textContent = `${data.confidence}% confidence`;
        confidenceBar.style.width = "0%";
        resultSection.style.display = "block";
        setTimeout(() => { confidenceBar.style.width = `${data.confidence}%`; }, 100);

        top3List.innerHTML = "";
        data.top3.forEach((item, i) => {
            const div = document.createElement("div");
            div.className = "rank-item";
            div.innerHTML = `
                <span class="rank-num">#${i + 1}</span>
                <span class="rank-label">${item.label}</span>
                <span class="rank-score">${item.confidence}%</span>
                <div class="rank-bar-bg"><div class="rank-bar" style="width:${item.confidence}%"></div></div>
            `;
            top3List.appendChild(div);
        });
    } catch (err) {
        topResult.textContent = "Error — is the backend running?";
        resultSection.style.display = "block";
    } finally {
        loadingOverlay.style.display = "none";
        analyzeBtn.disabled = false;
    }
});