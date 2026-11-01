/* ==========================================================================
   AI AcneCare — dashboard.js
   Behaviours specific to user & admin dashboard pages.
   ========================================================================== */
(function () {
  'use strict';

  // ---- Animated count-up for stat cards ----
  function countUp(el) {
    const target = parseFloat(el.dataset.count);
    const isDecimal = target % 1 !== 0;
    const duration = 1200;
    const start = performance.now();

    function tick(now) {
      const progress = Math.min((now - start) / duration, 1);
      const eased = 1 - Math.pow(1 - progress, 3);
      const value = target * eased;
      el.textContent = isDecimal ? value.toFixed(1) : Math.round(value).toLocaleString();
      if (progress < 1) requestAnimationFrame(tick);
      else el.textContent = isDecimal ? target.toFixed(1) : target.toLocaleString();
    }
    requestAnimationFrame(tick);
  }

  const counters = document.querySelectorAll('[data-count]');
  if (counters.length) {
    const observer = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            countUp(entry.target);
            observer.unobserve(entry.target);
          }
        });
      },
      { threshold: 0.4 }
    );
    counters.forEach((c) => observer.observe(c));
  }

  // ---- Circular result meters (severity / skin-type confidence) ----
  document.querySelectorAll('.result-meter').forEach((meter) => {
    const bar = meter.querySelector('.meter-bar');
    const valEl = meter.querySelector('.val');
    if (!bar || !valEl) return;
    const pct = parseFloat(meter.dataset.pct || '0');
    const radius = bar.r.baseVal.value;
    const circumference = 2 * Math.PI * radius;
    bar.style.strokeDasharray = circumference;
    bar.style.strokeDashoffset = circumference;
    requestAnimationFrame(() => {
      setTimeout(() => {
        bar.style.strokeDashoffset = circumference - (pct / 100) * circumference;
      }, 150);
    });
    let cur = 0;
    const step = () => {
      cur += Math.max(1, (pct - cur) / 8);
      if (cur >= pct) { cur = pct; valEl.textContent = Math.round(cur) + '%'; return; }
      valEl.textContent = Math.round(cur) + '%';
      requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  });

  // ---- Table search filter (history pages) ----
  const searchInput = document.querySelector('[data-table-search]');
  const table = document.querySelector('[data-searchable-table]');
  if (searchInput && table) {
    searchInput.addEventListener('input', () => {
      const q = searchInput.value.toLowerCase();
      table.querySelectorAll('tbody tr').forEach((row) => {
        row.style.display = row.textContent.toLowerCase().includes(q) ? '' : 'none';
      });
    });
  }

  // ---- Filter dropdown (severity / skin type) ----
  document.querySelectorAll('[data-filter-select]').forEach((select) => {
    select.addEventListener('change', () => {
      const value = select.value;
      const col = select.dataset.filterSelect;
      const rows = document.querySelectorAll(`[data-searchable-table] tbody tr`);
      rows.forEach((row) => {
        if (value === 'all') { row.style.display = ''; return; }
        const cellVal = row.dataset[col] || '';
        row.style.display = cellVal === value ? '' : 'none';
      });
    });
  });

  // ---- Simple pagination click state (visual only, dummy data) ----
  document.querySelectorAll('.pagination-premium .page-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      if (btn.classList.contains('disabled')) return;
      document.querySelectorAll('.pagination-premium .page-btn').forEach((b) => b.classList.remove('active'));
      if (!isNaN(parseInt(btn.textContent))) btn.classList.add('active');
    });
  });
})();
