/* ==========================================================================
   AI AcneCare — main.js
   Global behaviours shared across all pages.
   ========================================================================== */
(function () {
  'use strict';

  // ---- AOS init ----
  if (window.AOS) {
    AOS.init({ duration: 700, once: true, offset: 60, easing: 'ease-out-cubic' });
  }

  // ---- Navbar scroll shadow ----
  const navbar = document.querySelector('.navbar-glass');
  if (navbar) {
    const onScroll = () => navbar.classList.toggle('scrolled', window.scrollY > 12);
    document.addEventListener('scroll', onScroll);
    onScroll();
  }

  // ---- Back to top ----
  const backToTop = document.querySelector('.back-to-top');
  if (backToTop) {
    document.addEventListener('scroll', () => {
      backToTop.classList.toggle('show', window.scrollY > 500);
    });
    backToTop.addEventListener('click', () => window.scrollTo({ top: 0, behavior: 'smooth' }));
  }

  // ---- Mobile sidebar toggle (dashboard/admin layouts) ----
  const sidebarToggle = document.querySelector('.sidebar-toggle-mobile');
  const sidebar = document.querySelector('.app-sidebar');
  const backdrop = document.querySelector('.sidebar-backdrop');
  function closeSidebar() {
    sidebar && sidebar.classList.remove('show');
    backdrop && backdrop.classList.remove('show');
  }
  if (sidebarToggle && sidebar) {
    sidebarToggle.addEventListener('click', () => {
      sidebar.classList.toggle('show');
      backdrop && backdrop.classList.toggle('show');
    });
    backdrop && backdrop.addEventListener('click', closeSidebar);
  }

  // ---- Ripple effect on .ripple buttons ----
  document.querySelectorAll('.ripple').forEach((btn) => {
    btn.addEventListener('click', function (e) {
      const rect = this.getBoundingClientRect();
      const circle = document.createElement('span');
      const size = Math.max(rect.width, rect.height);
      circle.className = 'ripple-circle';
      circle.style.width = circle.style.height = size + 'px';
      circle.style.left = e.clientX - rect.left - size / 2 + 'px';
      circle.style.top = e.clientY - rect.top - size / 2 + 'px';
      this.appendChild(circle);
      setTimeout(() => circle.remove(), 650);
    });
  });

  // ---- Password visibility toggle ----
  document.querySelectorAll('.toggle-pass').forEach((toggle) => {
    toggle.addEventListener('click', () => {
      const input = toggle.parentElement.querySelector('input');
      if (!input) return;
      const isPass = input.type === 'password';
      input.type = isPass ? 'text' : 'password';
      toggle.classList.toggle('bi-eye', !isPass);
      toggle.classList.toggle('bi-eye-slash', isPass);
    });
  });

  // ---- Generic Bootstrap tooltip/popover activation ----
  document.querySelectorAll('[data-bs-toggle="tooltip"]').forEach((el) => {
    if (window.bootstrap) new bootstrap.Tooltip(el);
  });

  // ---- Active nav link highlighting based on current page ----
  const current = window.location.pathname.split('/').pop() || 'index.html';
  document.querySelectorAll('.nav-link-custom, .sidebar-link').forEach((link) => {
    const href = link.getAttribute('href');
    if (href === current) link.classList.add('active');
  });

  // ---- Simple toast helper (used by several pages) ----
  window.showToast = function (message, type = 'primary') {
    let container = document.querySelector('.toast-container');
    if (!container) {
      container = document.createElement('div');
      container.className = 'toast-container position-fixed bottom-0 end-0 p-4';
      container.style.zIndex = 1080;
      document.body.appendChild(container);
    }
    const toastEl = document.createElement('div');
    toastEl.className = `toast align-items-center text-white bg-${type} border-0`;
    toastEl.setAttribute('role', 'alert');
    toastEl.innerHTML = `<div class="d-flex">
        <div class="toast-body">${message}</div>
        <button type="button" class="btn-close btn-close-white me-2 m-auto" data-bs-dismiss="toast"></button>
      </div>`;
    container.appendChild(toastEl);
    const t = new bootstrap.Toast(toastEl, { delay: 3200 });
    t.show();
    toastEl.addEventListener('hidden.bs.toast', () => toastEl.remove());
  };
})();
