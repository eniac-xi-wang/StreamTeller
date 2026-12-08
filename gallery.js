const player = document.querySelector("#clip");
const choices = document.querySelectorAll(".choice");
const clipTitle = document.querySelector("#clip-title");
const clipNote = document.querySelector("#clip-note");
const clipSource = document.querySelector("#clip-source");
const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
let started = false;

for (const choice of choices) {
  choice.addEventListener("click", (event) => {
    if (event.button !== 0 || event.ctrlKey || event.shiftKey || event.metaKey || event.altKey) return;
    event.preventDefault();
    if (choice.getAttribute("aria-current") === "true") return;

    for (const other of choices) other.removeAttribute("aria-current");
    choice.setAttribute("aria-current", "true");
    const title = choice.querySelector("span").textContent;
    clipTitle.textContent = title;
    clipNote.textContent = choice.dataset.note;
    clipSource.href = choice.dataset.source;
    player.setAttribute("aria-label", title + ". Original, native StreamTeller, budget-matched StreamTeller, and FluxMem.");
    player.poster = choice.dataset.poster;
    player.src = choice.href;
    if (window.matchMedia("(max-width: 680px)").matches && player.getBoundingClientRect().top < 0) {
      player.scrollIntoView({ block: "start" });
    }
    started = true;
    if (!reducedMotion.matches) player.play().catch(() => {});
  });
}

player.addEventListener("play", () => { started = true; });
if ("IntersectionObserver" in window) {
  const observer = new IntersectionObserver(([entry]) => {
    if (entry.intersectionRatio >= 0.5 && !started && !reducedMotion.matches) {
      started = true;
      player.play().catch(() => {});
    } else if (!entry.isIntersecting) {
      player.pause();
    }
  }, { threshold: [0, 0.5] });
  observer.observe(player);
}
