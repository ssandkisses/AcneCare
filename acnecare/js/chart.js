/* ==========================================================================
   AI AcneCare — chart.js
   Chart.js configuration for the admin dashboard (dummy data).
   ========================================================================== */
(function () {
  'use strict';
  if (typeof Chart === 'undefined') return;

  Chart.defaults.font.family = "'Inter', sans-serif";
  Chart.defaults.color = '#5B6B82';

  const primary = '#4F8CFF';
  const accent = '#49C6FF';
  const success = '#32D583';
  const warning = '#F79009';
  const danger = '#F04438';
  const secondary = '#132238';

  // ---- Bar Chart: Analyses per month ----
  const barCtx = document.getElementById('barChart');
  if (barCtx) {
    new Chart(barCtx, {
      type: 'bar',
      data: {
        labels: ['Jan', 'Feb', 'Mar', 'Apr', 'Mei', 'Jun', 'Jul'],
        datasets: [
          {
            label: 'Jumlah Analisis',
            data: [120, 190, 160, 240, 280, 310, 260],
            backgroundColor: (ctx) => {
              const g = ctx.chart.ctx.createLinearGradient(0, 0, 0, 260);
              g.addColorStop(0, primary);
              g.addColorStop(1, accent);
              return g;
            },
            borderRadius: 8,
            maxBarThickness: 34,
          },
        ],
      },
      options: {
        plugins: { legend: { display: false } },
        scales: {
          y: { grid: { color: '#EEF3FB' }, beginAtZero: true },
          x: { grid: { display: false } },
        },
      },
    });
  }

  // ---- Pie Chart: Skin type distribution ----
  const pieCtx = document.getElementById('pieChart');
  if (pieCtx) {
    new Chart(pieCtx, {
      type: 'doughnut',
      data: {
        labels: ['Normal', 'Kering', 'Berminyak'],
        datasets: [
          {
            data: [38, 27, 35],
            backgroundColor: [success, warning, primary],
            borderWidth: 4,
            borderColor: '#fff',
          },
        ],
      },
      options: {
        cutout: '68%',
        plugins: { legend: { position: 'bottom', labels: { usePointStyle: true, padding: 18 } } },
      },
    });
  }

  // ---- Line Chart: Weekly trend ----
  const lineCtx = document.getElementById('lineChart');
  if (lineCtx) {
    new Chart(lineCtx, {
      type: 'line',
      data: {
        labels: ['Sen', 'Sel', 'Rab', 'Kam', 'Jum', 'Sab', 'Min'],
        datasets: [
          {
            label: 'Pengguna Aktif',
            data: [40, 55, 48, 62, 70, 58, 66],
            borderColor: primary,
            backgroundColor: (ctx) => {
              const g = ctx.chart.ctx.createLinearGradient(0, 0, 0, 220);
              g.addColorStop(0, 'rgba(79,140,255,0.28)');
              g.addColorStop(1, 'rgba(79,140,255,0)');
              return g;
            },
            fill: true,
            tension: 0.42,
            pointRadius: 4,
            pointBackgroundColor: '#fff',
            pointBorderColor: primary,
            pointBorderWidth: 2,
          },
        ],
      },
      options: {
        plugins: { legend: { display: false } },
        scales: {
          y: { grid: { color: '#EEF3FB' }, beginAtZero: true },
          x: { grid: { display: false } },
        },
      },
    });
  }

  // ---- Severity distribution bar (admin statistics) ----
  const severityCtx = document.getElementById('severityChart');
  if (severityCtx) {
    new Chart(severityCtx, {
      type: 'bar',
      data: {
        labels: ['Ringan', 'Sedang', 'Parah', 'Sangat Parah'],
        datasets: [
          {
            label: 'Jumlah Kasus',
            data: [210, 340, 165, 58],
            backgroundColor: [success, warning, danger, secondary],
            borderRadius: 8,
            maxBarThickness: 46,
          },
        ],
      },
      options: {
        indexAxis: 'y',
        plugins: { legend: { display: false } },
        scales: {
          x: { grid: { color: '#EEF3FB' }, beginAtZero: true },
          y: { grid: { display: false } },
        },
      },
    });
  }
})();
