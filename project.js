const heroVideo = document.querySelector("#hero-video");
const heroPlay = document.querySelector("#hero-play");

function updateHeroControl() {
  heroPlay.hidden = !heroVideo.paused || (heroVideo.currentTime > 0 && !heroVideo.ended);
}

heroVideo.controls = false;
heroPlay.addEventListener("click", () => {
  heroVideo.controls = true;
  heroVideo.play().catch(() => { heroPlay.hidden = true; });
});
heroVideo.addEventListener("play", updateHeroControl);
heroVideo.addEventListener("pause", updateHeroControl);
heroVideo.addEventListener("ended", updateHeroControl);
updateHeroControl();

const sceneNames = {
  oil: "Oil-painted rooftops",
  snow: "Snow-covered rooftops",
};
const viewNames = {
  whitebox: "whitebox view",
  rolling: "rolling-cache view",
  memory: "visibility-guided memory view",
};
const viewDescriptions = {
  whitebox: "The engine’s whitebox stream records the route layout, camera motion, and obstacles.",
  rolling: "The rolling cache keeps only the renderer’s recent history.",
  memory: "Visibility-guided memory recalls surfaces that return to view.",
};
const routeVideo = document.querySelector("#route-video");
const routeTitle = document.querySelector("#route-title");
const viewDescription = document.querySelector("#view-description");
const scenes = document.querySelectorAll("[data-scene]");
const views = document.querySelectorAll("[data-view]");
let scene = "oil";
let view = "memory";
let desiredTime = 0;
let resumePlayback = false;

function updateDemo(nextScene, nextView) {
  if (nextScene === scene && nextView === view) return;
  if (routeVideo.readyState > 0) {
    desiredTime = routeVideo.currentTime;
    resumePlayback = !routeVideo.paused && !routeVideo.ended;
  }
  if (nextScene !== scene) desiredTime = 0;
  scene = nextScene;
  view = nextView;

  for (const button of scenes) button.setAttribute("aria-pressed", button.dataset.scene === scene);
  for (const button of views) button.setAttribute("aria-pressed", button.dataset.view === view);
  routeTitle.textContent = sceneNames[scene];
  viewDescription.textContent = viewDescriptions[view];
  routeVideo.setAttribute("aria-label", `${sceneNames[scene]}, ${viewNames[view]}`);
  routeVideo.poster = `assets/media/${scene}-${view}.jpg`;
  routeVideo.src = `assets/media/${scene}-${view}.mp4`;
  routeVideo.load();
}

routeVideo.addEventListener("loadedmetadata", () => {
  if (routeVideo.src !== routeVideo.currentSrc) return;
  if (desiredTime > 0 && Number.isFinite(routeVideo.duration)) {
    routeVideo.currentTime = Math.min(desiredTime, Math.max(0, routeVideo.duration - 0.05));
  }
  if (resumePlayback) routeVideo.play().catch(() => {});
  desiredTime = 0;
  resumePlayback = false;
});

for (const button of scenes) button.addEventListener("click", () => updateDemo(button.dataset.scene, view));
for (const button of views) button.addEventListener("click", () => updateDemo(scene, button.dataset.view));

const citation = document.querySelector("#bibtex");
const copyButton = document.querySelector("#copy-citation");
const copyStatus = document.querySelector("#copy-status");
let copyTimeout;
copyButton.hidden = false;

copyButton.addEventListener("click", async () => {
  let copied = false;
  try {
    await navigator.clipboard.writeText(citation.textContent);
    copied = true;
  } catch {
    const selection = window.getSelection();
    const range = document.createRange();
    range.selectNodeContents(citation);
    selection.removeAllRanges();
    selection.addRange(range);
    copied = document.execCommand("copy");
    if (copied) selection.removeAllRanges();
  }
  copyButton.textContent = copied ? "Copied" : "Selected";
  copyStatus.textContent = copied ? "BibTeX copied to the clipboard." : "BibTeX selected for copying.";
  clearTimeout(copyTimeout);
  copyTimeout = setTimeout(() => { copyButton.textContent = "Copy"; }, 2100);
});
