(function () {
  function buildOption(data, valueKey, metric) {
    return {
      title: [
        { text: "SimpleVQA · " + metric, subtext: metric + " (%) ↑" },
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
          return item.name + "<br>" + metric + ": " + Number(item.value).toFixed(2);
        }
      },
      series: [
        {
          name: metric,
          type: "bar",
          barWidth: "28%",
          data: data.map(function (row) { return row[valueKey]; }),
          itemStyle: { color: "#FF7018", borderRadius: [3, 3, 0, 0] },
          label: {
            show: true,
            position: "top",
            formatter: function (params) { return Number(params.value).toFixed(2); }
          }
        }
      ]
    };
  }

  return {
    correct: function (data) { return buildOption(data, "correct", "Correct"); },
    fscore: function (data) { return buildOption(data, "fscore", "F-score"); }
  };
})()
