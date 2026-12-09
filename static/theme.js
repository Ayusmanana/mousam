// choose the theme before the page appears, so it doesn't flash
(function () {
    let saved = null;
    try {
        saved = localStorage.getItem("mousam-theme");
    } catch (e) {}

    const prefersDark = window.matchMedia("(prefers-color-scheme: dark)").matches;
    document.documentElement.dataset.theme = saved || (prefersDark ? "dark" : "light");
})();

// switch theme when the button is clicked
document.addEventListener("DOMContentLoaded", function () {
    const button = document.getElementById("theme-toggle");

    button.addEventListener("click", function () {
        const current = document.documentElement.dataset.theme;
        const next = current === "dark" ? "light" : "dark";
        document.documentElement.dataset.theme = next;

        try {
            localStorage.setItem("mousam-theme", next);
        } catch (e) {}
    });
});