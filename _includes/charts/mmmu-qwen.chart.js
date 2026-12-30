(function () {
  function format(value) {
    var number = Number(value);
    return Number.isInteger(number) ? number.toFixed(1) : String(number);
  }

  function buildOption(data, key, benchmark, metric) {
    return {
      title: [
        { text: benchmark + " · 五个模型", subtext: metric + " (%) ↑" },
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
          return item.name + "<br>" + metric + ": " + format(item.value);
        }
      },
      series: [
        {
          name: metric,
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

  return {
    mmmu: function (data) {
      return buildOption(data, "mmmu", "MMMU", "Micro-averaged Accuracy");
    },
    mmmuPro: function (data) {
      return buildOption(data, "mmmu_pro", "MMMU-Pro", "Accuracy");
    }
  };
})()
