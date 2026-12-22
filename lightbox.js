(function () {
  "use strict";

  const lightbox = document.querySelector(".lightbox");
  if (!lightbox) return;

  const image = lightbox.querySelector(".lightbox-img, #lightboxImg");
  const closeButton = lightbox.querySelector(".lightbox-close");
  const caption = lightbox.querySelector(".lightbox-caption, #lightboxCaption");
  if (!image) return;

  const triggerSelector =
    ".js-lightbox, .gallery img, .portrait-figure img, .screenshot-figure img, [data-lightbox]";
  const triggers = Array.from(document.querySelectorAll(triggerSelector))
    .filter(function (trigger) {
      return !trigger.closest(".showcase-strip, .showcase-marquee");
    });

  if (!triggers.length) return;

  function isOpen() {
    return lightbox.classList.contains("open") || lightbox.classList.contains("is-open");
  }

  function openLightbox(trigger) {
    const source = trigger.currentSrc || trigger.src;
    if (!source) return;

    image.src = source;
    image.alt = trigger.alt || "";

    if (caption) {
      const figure = trigger.closest("figure");
      const figcaption = figure ? figure.querySelector("figcaption") : null;
      caption.textContent = figcaption ? figcaption.textContent.trim() : trigger.alt || "";
    }

    lightbox.classList.add("is-open");
    document.body.style.overflow = "hidden";
  }

  function closeLightbox() {
    if (!isOpen()) return;
    lightbox.classList.remove("open");
    lightbox.classList.remove("is-open");
    document.body.style.overflow = "";
    image.src = "";
    if (caption) caption.textContent = "";
  }

  triggers.forEach(function (trigger) {
    trigger.setAttribute("tabindex", trigger.getAttribute("tabindex") || "0");
    trigger.style.cursor = "zoom-in";
    trigger.addEventListener("click", function () {
      openLightbox(trigger);
    });
    trigger.addEventListener("keydown", function (event) {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        openLightbox(trigger);
      }
    });
  });

  if (closeButton) closeButton.addEventListener("click", closeLightbox);
  lightbox.addEventListener("click", function (event) {
    if (event.target === lightbox || event.target === image) closeLightbox();
  });
  document.addEventListener("keydown", function (event) {
    if (event.key === "Escape" && isOpen()) closeLightbox();
  });
})();
