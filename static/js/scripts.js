document.addEventListener("DOMContentLoaded", () => {
    const form = document.querySelector(".upload-form");
    const loadingMessage = document.getElementById("loading-message");
    const resultSection = document.getElementById("result-section");
    const refreshContainer = document.getElementById("refresh-container");
    const refreshButton = document.getElementById("refresh-button");

    // Show loading message and hide other sections on form submission
    if (form) {
        form.addEventListener("submit", () => {
            if (loadingMessage) loadingMessage.style.display = "block"; // Show loading
            if (resultSection) resultSection.style.display = "none"; // Hide results
            if (refreshContainer) refreshContainer.style.display = "none"; // Hide refresh
        });
    }

    // Refresh button functionality
    if (refreshButton) {
        refreshButton.addEventListener("click", () => {
            // Reload the page to reset all states
            window.location.href = '/';
        });
    }
});
document.addEventListener("DOMContentLoaded", () => {
    const form = document.querySelector(".upload-form");
    const speechBubble = document.querySelector(".speech-box p");

    form.addEventListener("submit", () => {
        if (speechBubble) {
            speechBubble.textContent = "Analyzing your video... Stay tuned!";
        }
    });
});
