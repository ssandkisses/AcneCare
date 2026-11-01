/* ==========================================================================
   AI AcneCare — animation.js
   Ambient decorative motion: floating shapes, subtle parallax.
   ========================================================================== */
(function () {
  'use strict';

  // ---- Subtle mouse parallax on hero visual ----
  const heroVisual = document.querySelector('.hero-visual');
  if (heroVisual && window.matchMedia('(pointer:fine)').matches) {
    document.querySelector('.hero') &&
      document.querySelector('.hero').addEventListener('mousemove', (e) => {
        const x = (e.clientX / window.innerWidth - 0.5) * 14;
        const y = (e.clientY / window.innerHeight - 0.5) * 14;
        heroVisual.style.transform = `translate(${x}px, ${y}px)`;
      });
  }

  // ---- Respect reduced motion ----
  const prefersReduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  if (prefersReduced) {
    document.querySelectorAll('.blur-circle, .floating-card, .shape').forEach((el) => {
      el.style.animation = 'none';
    });
  }

  // ---- Reveal counter badges with a slight stagger (landing testimonials, features) ----
  const staggerGroups = document.querySelectorAll('[data-stagger]');
  staggerGroups.forEach((group) => {
    Array.from(group.children).forEach((child, i) => {
      child.style.transitionDelay = i * 80 + 'ms';
    });
  });
})();
