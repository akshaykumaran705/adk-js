/**
 * @license
 * Copyright 2026 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import {
  ProxyTracerProvider,
  trace,
  type Tracer,
  type TracerProvider,
} from '@opentelemetry/api';
import {BasicTracerProvider} from '@opentelemetry/sdk-trace-base';
import {afterEach, beforeEach, describe, expect, it, vi} from 'vitest';

import {
  getTracer,
  resetMissingTracerProviderWarning,
} from '../../src/telemetry/api/internal/trace/tracer.js';
import {logger} from '../../src/utils/logger.js';

const OTEL_CONFIG_ENV_VARS = [
  'OTEL_EXPORTER_OTLP_ENDPOINT',
  'OTEL_EXPORTER_OTLP_TRACES_ENDPOINT',
  'OTEL_EXPORTER_OTLP_LOGS_ENDPOINT',
  'OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT',
] as const;

describe('getTracer missing TracerProvider diagnostic warning', () => {
  let activeProvider: BasicTracerProvider | undefined;

  beforeEach(() => {
    trace.disable();
    resetMissingTracerProviderWarning();
    for (const envVar of OTEL_CONFIG_ENV_VARS) {
      vi.stubEnv(envVar, undefined);
    }
  });

  afterEach(async () => {
    await activeProvider?.shutdown();
    activeProvider = undefined;
    trace.disable();
    resetMissingTracerProviderWarning();
    vi.unstubAllEnvs();
    vi.restoreAllMocks();
  });

  it('does not warn when no OpenTelemetry environment variables are set', () => {
    const warnSpy = vi.spyOn(logger, 'warn').mockImplementation(() => {});

    getTracer();
    getTracer();

    expect(warnSpy).not.toHaveBeenCalled();
  });

  it.each(['', '   '])(
    'does not warn when OpenTelemetry environment variables are %j',
    (blankValue) => {
      const warnSpy = vi.spyOn(logger, 'warn').mockImplementation(() => {});
      for (const envVar of OTEL_CONFIG_ENV_VARS) {
        vi.stubEnv(envVar, blankValue);
      }

      getTracer();

      expect(warnSpy).not.toHaveBeenCalled();
    },
  );

  it.each(['NO_CONTENT', 'no_content', 'false', 'FALSE', '0', 'unrecognized'])(
    'does not warn when OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT is %j',
    (value) => {
      const warnSpy = vi.spyOn(logger, 'warn').mockImplementation(() => {});
      vi.stubEnv('OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT', value);

      getTracer();

      expect(warnSpy).not.toHaveBeenCalled();
    },
  );

  it.each(['EVENT_ONLY', 'event_only', 'true', '1'])(
    'does not warn for logs-only capture (%j) without a trace endpoint',
    (captureValue) => {
      const warnSpy = vi.spyOn(logger, 'warn').mockImplementation(() => {});
      vi.stubEnv(
        'OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT',
        captureValue,
      );

      getTracer();
      getTracer();

      expect(warnSpy).not.toHaveBeenCalled();
    },
  );

  it('does not warn when only OTEL_EXPORTER_OTLP_LOGS_ENDPOINT is set', () => {
    const warnSpy = vi.spyOn(logger, 'warn').mockImplementation(() => {});
    vi.stubEnv(
      'OTEL_EXPORTER_OTLP_LOGS_ENDPOINT',
      'http://localhost:4318/v1/logs',
    );

    getTracer();
    getTracer();

    expect(warnSpy).not.toHaveBeenCalled();
  });

  it.each([
    {
      envVar: 'OTEL_EXPORTER_OTLP_ENDPOINT',
      value: 'http://localhost:4318',
    },
    {
      envVar: 'OTEL_EXPORTER_OTLP_TRACES_ENDPOINT',
      value: 'http://localhost:4318/v1/traces',
    },
    {
      envVar: 'OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT',
      value: 'SPAN_ONLY',
    },
    {
      envVar: 'OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT',
      value: ' span_and_event ',
    },
  ])(
    'warns once when $envVar is $value without an active TracerProvider',
    ({envVar, value}) => {
      const warnSpy = vi.spyOn(logger, 'warn').mockImplementation(() => {});
      vi.stubEnv(envVar, value);

      getTracer();
      getTracer();

      expect(warnSpy).toHaveBeenCalledTimes(1);
      const message = String(warnSpy.mock.calls[0]?.[0] ?? '');
      expect(message).toContain('TracerProvider');
      expect(message).toContain('maybeSetOtelProviders');
      expect(message).toContain('@opentelemetry/api');
    },
  );

  it('warns once when OTEL_EXPORTER_OTLP_TRACES_ENDPOINT is set alongside EVENT_ONLY', () => {
    const warnSpy = vi.spyOn(logger, 'warn').mockImplementation(() => {});
    vi.stubEnv(
      'OTEL_EXPORTER_OTLP_TRACES_ENDPOINT',
      'http://localhost:4318/v1/traces',
    );
    vi.stubEnv(
      'OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT',
      'EVENT_ONLY',
    );

    getTracer();
    getTracer();

    expect(warnSpy).toHaveBeenCalledTimes(1);
  });

  it('still warns once if OpenTelemetry environment variables are set after an earlier call', () => {
    const warnSpy = vi.spyOn(logger, 'warn').mockImplementation(() => {});
    vi.stubEnv(
      'OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT',
      'EVENT_ONLY',
    );

    getTracer();
    expect(warnSpy).not.toHaveBeenCalled();

    vi.stubEnv('OTEL_EXPORTER_OTLP_ENDPOINT', 'http://localhost:4318');
    getTracer();
    getTracer();

    expect(warnSpy).toHaveBeenCalledTimes(1);
  });

  it('does not warn when an active TracerProvider is registered', () => {
    const warnSpy = vi.spyOn(logger, 'warn').mockImplementation(() => {});
    vi.stubEnv('OTEL_EXPORTER_OTLP_ENDPOINT', 'http://localhost:4318');
    activeProvider = new BasicTracerProvider();
    trace.setGlobalTracerProvider(activeProvider);

    getTracer();
    getTracer();

    expect(warnSpy).not.toHaveBeenCalled();
  });

  it('warns when the ProxyTracerProvider delegate has a minified constructor name', () => {
    const warnSpy = vi.spyOn(logger, 'warn').mockImplementation(() => {});
    const noopTracer = new ProxyTracerProvider()
      .getDelegate()
      .getTracer('noop');

    class MinifiedNoopTracerProvider implements TracerProvider {
      getTracer(): Tracer {
        return noopTracer;
      }
    }
    Object.defineProperty(MinifiedNoopTracerProvider, 'name', {value: 'a'});
    const minifiedDelegate = new MinifiedNoopTracerProvider();

    vi.spyOn(ProxyTracerProvider.prototype, 'getDelegate').mockReturnValue(
      minifiedDelegate,
    );
    vi.stubEnv('OTEL_EXPORTER_OTLP_ENDPOINT', 'http://localhost:4318');

    getTracer();

    expect(warnSpy).toHaveBeenCalledTimes(1);
  });
});
