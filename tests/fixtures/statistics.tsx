import React from "react";
import { createRoot } from "react-dom/client";
import { mockIPC } from "@tauri-apps/api/mocks";
import {
  events,
  type StatisticsRange,
  type StatisticsSummary,
} from "../../src/bindings";
import { StatisticsSettings } from "../../src/components/settings/statistics/StatisticsSettings";
import "../../src/i18n";

const scenario = new URLSearchParams(window.location.search).get("scenario");
const commandCalls: Array<{ command: string; payload: unknown }> = [];

const populatedSummary = (range: StatisticsRange): StatisticsSummary => ({
  range,
  transcription_count: 42,
  total_words: 1_234,
  average_words: 29.4,
  total_audio_duration_ms: 3_600_000,
  average_audio_duration_ms: 85_714,
  approximate_words_per_minute: 20.6,
  transcription_latency: {
    sample_count: 42,
    minimum_ms: 240,
    average_ms: 480,
    maximum_ms: 960,
  },
  post_processing_latency: {
    sample_count: 12,
    minimum_ms: 540,
    average_ms: 920,
    maximum_ms: 1_440,
  },
});

let summary = populatedSummary({ start_ms: 0, end_ms: Date.now() + 1 });
let queryCount = 0;
if (scenario === "empty") {
  summary = {
    ...summary,
    transcription_count: 0,
    total_words: 0,
    average_words: null,
    total_audio_duration_ms: 0,
    average_audio_duration_ms: null,
    approximate_words_per_minute: null,
    transcription_latency: {
      sample_count: 0,
      minimum_ms: null,
      average_ms: null,
      maximum_ms: null,
    },
    post_processing_latency: {
      sample_count: 0,
      minimum_ms: null,
      average_ms: null,
      maximum_ms: null,
    },
  };
}
if (scenario === "no-post-processing") {
  summary = {
    ...summary,
    post_processing_latency: {
      sample_count: 0,
      minimum_ms: null,
      average_ms: null,
      maximum_ms: null,
    },
  };
}
if (scenario === "no-wpm") {
  summary = {
    ...summary,
    approximate_words_per_minute: null,
  };
}

mockIPC(
  (command, payload) => {
    commandCalls.push({ command, payload });
    if (command === "get_statistics_summary") {
      if (scenario === "error") throw "query failed";
      const range = (payload as { range: StatisticsRange }).range;
      queryCount += 1;
      const response = {
        ...summary,
        range,
        transcription_count:
          scenario === "stale"
            ? queryCount === 1
              ? 99
              : 7
            : summary.transcription_count,
      };
      if (scenario === "stale" && queryCount === 1) {
        return new Promise((resolve) =>
          setTimeout(() => resolve(response), 150),
        );
      }
      return response;
    }
    if (command === "reset_statistics") {
      if (scenario === "reset-error") throw "reset failed";
      summary = {
        ...summary,
        transcription_count: 0,
        total_words: 0,
        average_words: null,
        total_audio_duration_ms: 0,
        average_audio_duration_ms: null,
        approximate_words_per_minute: null,
      };
      queueMicrotask(() => void events.statisticsUpdatedEvent.emit());
      return 42;
    }
    throw `Unexpected command: ${command}`;
  },
  { shouldMockEvents: true },
);

declare global {
  interface Window {
    statisticsFixture: {
      calls: typeof commandCalls;
      setCount: (count: number) => void;
      emitUpdate: () => Promise<void>;
    };
  }
}

window.statisticsFixture = {
  calls: commandCalls,
  setCount: (count) => {
    summary = { ...summary, transcription_count: count };
  },
  emitUpdate: async () => {
    await events.statisticsUpdatedEvent.emit();
  },
};

createRoot(document.getElementById("root")!).render(<StatisticsSettings />);
