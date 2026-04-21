from processmining import eventlog, metrics

from kg.builder_input_loader import load_builder_text_inputs


def load_eventlog_inputs(scenario: dict) -> dict:
    data_sources = scenario["data_sources"]
    eventlog_path = data_sources["eventlog_path"]

    if not eventlog_path:
        raise ValueError("Scenario does not define a runnable eventlog_path.")

    builder_texts = load_builder_text_inputs(scenario)

    df_raw = eventlog.load(eventlog_path)
    df_clean = eventlog.preprocess(df_raw)

    stations_md = metrics.compute(df_clean).to_string(index=False)
    sequence_text = eventlog.to_sequence_text(df_clean)

    return {
        "stations_md": stations_md,
        "sequence_text": sequence_text,
        "buffers_info": builder_texts["buffers_info"],
        "defect_info": builder_texts["defect_info"],
        "cpd_info": builder_texts["cpd_info"],
        "source_summary": {
            "input_mode": "eventlog",
            "eventlog_path": eventlog_path,
        },
    }