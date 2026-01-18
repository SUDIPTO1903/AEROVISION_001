const ctx = document.getElementById("healthChart").getContext("2d");

let cycles = [];
let health = [];

// ================= LOAD CSV =================

fetch("engine_1_health_history.csv")
  .then(response => response.text())
  .then(text => {
    const rows = text.trim().split("\n").slice(1);

    rows.forEach(row => {
      const [cycle, , h] = row.split(",");
      cycles.push(Number(cycle));
      health.push(Number(h));
    });

    drawChart();
  });

// ================= DRAW CHART =================

function drawChart() {
  const chart = new Chart(ctx, {
    type: "line",
    data: {
      labels: [],
      datasets: [{
        label: "Health (%)",
        data: [],
        borderWidth: 3,
        tension: 0.4,
        fill: true
      }]
    },
    options: {
      animation: {
        duration: 1200,
        easing: "easeOutQuart"
      },
      responsive: true,
      interaction: {
        mode: "nearest",
        intersect: false
      },
      plugins: {
        zoom: {
          zoom: {
            wheel: { enabled: true },
            pinch: { enabled: true },
            mode: "x"
          },
          pan: {
            enabled: true,
            mode: "x"
          }
        },
        tooltip: {
          callbacks: {
            label: ctx => `Health: ${ctx.raw.toFixed(2)} %`
          }
        }
      },
      scales: {
        x: {
          title: { display: true, text: "Cycle" }
        },
        y: {
          min: 0,
          max: 100,
          title: { display: true, text: "Health (%)" }
        }
      }
    }
  });

  animate(chart);
}

// ================= ANIMATION =================

function animate(chart) {
  let i = 0;

  const interval = setInterval(() => {
    if (i >= cycles.length) {
      clearInterval(interval);
      return;
    }

    chart.data.labels.push(cycles[i]);
    chart.data.datasets[0].data.push(health[i]);
    chart.update();

    i++;
  }, 50); // speed of animation
}
