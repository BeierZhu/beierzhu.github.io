(function () {
  // Each metric is a separate chart. Lower is better only for CHAIR.
  var metrics = {
    chairs: { bench: "CHAIR", label: "CHAIRs", down: true, max: 60 },
    chairi: { bench: "CHAIR", label: "CHAIRi", down: true, max: 10 },
    pope_f1: { bench: "POPE", label: "F1", max: 100 },
    pope_accuracy: { bench: "POPE", label: "Accuracy", max: 100 },
    hallusion_aacc: { bench: "HallusionBench", label: "aAcc", max: 100 },
    hallusion_facc: { bench: "HallusionBench", label: "fAcc", max: 100 },
    hallusion_qacc: { bench: "HallusionBench", label: "qAcc", max: 100 }
  };

  // Keep the supplied precision; whole numbers use one decimal.
  function format(value) {
    var number = Number(value);
    return Number.isInteger(number) ? number.toFixed(1) : String(number);
  }

  function buildOption(data, key) {
    var metric = metrics[key];
    return {
      title: [
        { text: metric.bench + " · " + metric.label, subtext: metric.label + " (%) " + (metric.down ? "↓" : "↑") },
        { text: "" }
      ],
      xAxis: {
        type: "category",
        data: data.map(function (row) { return row.model; }),
        axisLabel: {
          formatter: function (name) { return name.replace(/-(?=[^-]*$)/, "\n"); }
        }
      },
      yAxis: {
        type: "value",
        min: 0,
        max: metric.max,
        axisLabel: { formatter: function (value) { return String(Number(value)); } }
      },
      tooltip: {
        trigger: "axis",
        formatter: function (params) {
          if (!params) return "";
          var item = Array.isArray(params) ? params[0] : params;
          if (!item || item.value == null) return "";
          return item.name + "<br>" + metric.label + ": " + format(item.value);
        }
      },
      series: [
        {
          name: metric.label,
          type: "bar",
          barWidth: "28%",
          data: data.map(function (row) { return row[key]; }),
          itemStyle: { color: "#FF7018", borderRadius: [3, 3, 0, 0] },
          label: {
            show: true,
            position: "top",
            formatter: function (params) { return format(params.value); }
          }
        }
      ]
    };
  }

  var builders = {};
  Object.keys(metrics).forEach(function (key) {
    builders[key] = function (data) { return buildOption(data, key); };
  });
  return builders;
})()
