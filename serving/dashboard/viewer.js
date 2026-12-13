(() => {
  const review = document.querySelector(".review");
  if (!review) return;
  const viewport = review.querySelector(".viewport");
  const caption = review.querySelector(".scan-caption");
  const overlayCaption = caption.textContent;
  const overlay = viewport.querySelector(".overlay");
  const original = viewport.querySelector(".original");
  const views = review.querySelectorAll("[data-view]");
  let zoom = 1;

  for (const button of views) {
    button.onclick = () => {
      for (const view of views) view.setAttribute("aria-pressed", String(view === button));
      const showOverlay = button.dataset.view === "overlay";
      original.hidden = showOverlay;
      if (overlay) overlay.hidden = !showOverlay;
      caption.textContent = showOverlay ? overlayCaption : original.alt;
    };
  }

  const controls = review.querySelectorAll("[data-zoom]");
  for (const button of controls) {
    button.onclick = () => {
      zoom += Number(button.dataset.zoom) * 0.5;
      viewport.style.setProperty("--zoom", zoom);
      controls[0].disabled = zoom >= 3;
      controls[1].disabled = zoom <= 1;
      viewport.scrollLeft = (viewport.scrollWidth - viewport.clientWidth) / 2;
      viewport.scrollTop = (viewport.scrollHeight - viewport.clientHeight) / 2;
    };
  }
  const download = document.querySelector(".actions a");
  download.onclick = () => {
    download.href = "data:application/json;base64," + download.dataset.report;
  };
  document.querySelector(".actions .print").onclick = () => window.print();
})();
