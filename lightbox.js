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
      return !trigger.closest(".showcase-strip, .showcase-marquee, .photo-card");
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
  let touchStartX = 0;
  let touchStartY = 0;
  lightbox.addEventListener("touchstart", function (event) {
    const touch = event.changedTouches[0];
    touchStartX = touch.clientX;
    touchStartY = touch.clientY;
  }, { passive: true });
  lightbox.addEventListener("touchend", function (event) {
    const touch = event.changedTouches[0];
    const deltaX = touch.clientX - touchStartX;
    const deltaY = touch.clientY - touchStartY;
    if (Math.abs(deltaX) > 50 && Math.abs(deltaX) > Math.abs(deltaY) * 1.25) {
      const currentIndex = triggers.indexOf(triggers.find(function (trigger) {
        return (trigger.currentSrc || trigger.src) === image.src;
      }));
      const nextIndex = deltaX > 0 ? currentIndex - 1 : currentIndex + 1;
      if (currentIndex >= 0 && triggers.length) {
        openLightbox(triggers[(nextIndex + triggers.length) % triggers.length]);
      }
    }
  }, { passive: true });
  document.addEventListener("keydown", function (event) {
    if (!isOpen()) return;
    if (event.key === "Escape") closeLightbox();
    if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
      event.preventDefault();
      const currentIndex = triggers.findIndex(function (trigger) {
        return (trigger.currentSrc || trigger.src) === image.src;
      });
      if (currentIndex >= 0) {
        const delta = event.key === "ArrowLeft" ? -1 : 1;
        openLightbox(triggers[(currentIndex + delta + triggers.length) % triggers.length]);
      }
    }
  });
})();
