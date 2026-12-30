(function () {
  var benchmarks = {
    mathvista: { name: "MathVista", key: "mathvista" },
    mathVision: { name: "MATH-Vision", key: "math_vision" },
    mathverse: { name: "MathVerse", key: "mathverse" },
    weMath: { name: "We-Math", key: "we_math" }
  };

  function format(value) {
    var number = Number(value);
    return Number.isInteger(number) ? number.toFixed(1) : String(number);
  }

  function buildOption(data, benchmark) {
    return {
      title: [
        { text: benchmark.name + " · 五个模型", subtext: "Accuracy (%) ↑" },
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
        max: 100,
        axisLabel: { formatter: function (value) { return String(Number(value)); } }
      },
      tooltip: {
        trigger: "axis",
        formatter: function (params) {
          if (!params) return "";
          var item = Array.isArray(params) ? params[0] : params;
          if (!item || item.value == null) return "";
          return item.name + "<br>Accuracy: " + format(item.value);
        }
      },
      series: [
        {
          name: "Accuracy",
          type: "bar",
          barWidth: "28%",
          data: data.map(function (row) { return row[benchmark.key]; }),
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
  Object.keys(benchmarks).forEach(function (key) {
    builders[key] = function (data) { return buildOption(data, benchmarks[key]); };
  });
  return builders;
})()
