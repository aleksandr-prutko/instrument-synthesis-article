"use strict";

(() => {
  const FRAME = 1024;
  const PLOT = 256;
  const PART_SAMPLES = 128;
  const PARTS = 3;
  const SATURATION_OFFSET = PARTS * 3;
  const SATURATION_BOUNDS = [[0, 2], [-.5, .5]];
  const TAU = 2 * Math.PI;
  const RESPONSE_MIN_HZ = 20;
  const RESPONSE_MAX_HZ = 20000;
  const RESPONSE_POINTS = 900;
  const SPECTRUM_MIN_HZ = 80;
  const SPECTRUM_MAX_HZ = 20000;
  const SPECTRUM_FLOOR_DB = -85;
  const clamp = (x, low, high) => Math.max(low, Math.min(high, x));
  const peak = values => values.reduce((max, value) => Math.max(max, Math.abs(value)), 0);
  const pitchRatio = semitones => 2 ** (semitones / 12);

  function spectrogram(signal, rate, start, end) {
    const { fft } = globalThis.SaxTrajectoryDSP;
    const size = 2048;
    const columns = Math.max(2, Math.ceil((end - start) / (rate * .01)) + 1);
    const rows = 160;
    const levels = new Uint8Array(columns * rows);
    const window = Float64Array.from({ length: size }, (_, i) => .5 - .5 * Math.cos(TAU * i / size));
    const bins = Float64Array.from({ length: rows }, (_, row) =>
      SPECTRUM_MIN_HZ * (SPECTRUM_MAX_HZ / SPECTRUM_MIN_HZ) ** (1 - row / (rows - 1)) * size / rate);
    const halfStep = Math.sqrt(bins[0] / bins[1]);
    const bands = Array.from(bins, bin => [Math.ceil(bin / halfStep), Math.floor(bin * halfStep)]);
    const real = new Float64Array(size), imag = new Float64Array(size);
    const magnitudes = new Float64Array(size / 2 + 1);
    for (let column = 0; column < columns; column++) {
      const first = Math.round(start + (end - start) * column / (columns - 1)) - size / 2;
      for (let i = 0; i < size; i++) real[i] = (signal[first + i] ?? 0) * window[i];
      imag.fill(0);
      fft(real, imag);
      for (let i = 0; i < magnitudes.length; i++) magnitudes[i] = Math.hypot(real[i], imag[i]);
      for (let row = 0; row < rows; row++) {
        const bin = bins[row], lower = Math.floor(bin), fraction = bin - lower;
        const [firstBin, lastBin] = bands[row];
        let magnitude = (1 - fraction) * magnitudes[lower] + fraction * magnitudes[lower + 1];
        // Keep narrow harmonics visible where a log-frequency row spans several FFT bins.
        for (let i = firstBin; i <= lastBin; i++) magnitude = Math.max(magnitude, magnitudes[i]);
        const db = 20 * Math.log10(Math.max(1e-9, magnitude * 4 / size));
        levels[row * columns + column] = Math.round(255 * clamp(1 - db / SPECTRUM_FLOOR_DB, 0, 1));
      }
    }
    return { columns, rows, levels };
  }

  function transposeClock(clock, first, semitones) {
    if (!semitones) return clock;
    const ratio = pitchRatio(semitones);
    return clock.map(phase => first + (phase - first) * ratio);
  }

  function spectrum(kernel, size) {
    const real = new Float64Array(size);
    const imag = new Float64Array(size);
    real.set(kernel);
    globalThis.SaxTrajectoryDSP.fft(real, imag);
    return [real, imag];
  }

  function convolve(real, imag, [hr, hi]) {
    const { fft } = globalThis.SaxTrajectoryDSP;
    fft(real, imag);
    for (let i = 0; i < real.length; i++) {
      const r = real[i];
      real[i] = r * hr[i] - imag[i] * hi[i];
      imag[i] = r * hi[i] + imag[i] * hr[i];
    }
    fft(real, imag, true);
  }

  function responseDb([real, imag], sampleRate) {
    return Float32Array.from({ length: RESPONSE_POINTS }, (_, i) => {
      const hz = RESPONSE_MIN_HZ * (RESPONSE_MAX_HZ / RESPONSE_MIN_HZ) ** (i / (RESPONSE_POINTS - 1));
      const bin = hz * real.length / sampleRate;
      const left = Math.floor(bin), fraction = bin - left;
      const re = real[left] + fraction * (real[left + 1] - real[left]);
      const im = imag[left] + fraction * (imag[left + 1] - imag[left]);
      return 20 * Math.log10(Math.max(1e-6, Math.hypot(re, im)));
    });
  }

  function prepare(data) {
    const { decode } = globalThis.SaxTrajectoryDSP;
    const model = { ...data };
    for (const key of ["clock", "times", "partControls", "partsGrid", "atomFrames",
      "controls", "kernel", "dryKernel", "addition", "reverb", "highForm", "highDelay", "highEnvelope"]) {
      model[key] = decode(data[key]);
    }
    model.parts = Array.from({ length: PARTS }, (_, i) =>
      model.partsGrid.subarray(i * FRAME, (i + 1) * FRAME)
    );
    model.size = 2 ** Math.ceil(Math.log2(model.clock.length + model.kernel.length - 1));
    model.originalResonator = {
      spectrum: spectrum(model.kernel, model.size),
      response: responseDb(spectrum(model.dryKernel, model.size), model.rate),
    };
    const angles = Array.from({ length: FRAME }, (_, i) => TAU * (i / 512 - 1 - data.anchor));
    model.sin = angles.map(angle => Math.sin(angle) * 512 / TAU);
    model.cos = angles.map(angle => (1 - Math.cos(angle)) * 512 / TAU);
    return model;
  }

  function pitchedSchedule(model, semitones) {
    if (!semitones) return model;
    if (model.pitched?.semitones === semitones) return model.pitched;

    const { fft, interp } = globalThis.SaxTrajectoryDSP;
    const ratio = pitchRatio(semitones);
    const clock = transposeClock(model.clock, model.first, semitones);
    const count = Math.round((model.times.length - 1) * ratio) + 1;
    const sampleIndices = Float64Array.from(clock, (_, i) => i);
    const times = Float64Array.from({ length: count }, (_, i) =>
      interp(clock, sampleIndices, model.first + i)
    );
    const channels = {};
    for (const [name, stride] of [["controls", 6], ["partControls", PARTS * 3], ["atomFrames", PART_SAMPLES]]) {
      const values = new Float64Array(times.length * stride);
      const original = model[name];
      let left = 0;
      for (let i = 0; i < times.length; i++) {
        while (left < model.times.length - 2 && model.times[left + 1] < times[i]) left++;
        const fraction = clamp((times[i] - model.times[left]) / (model.times[left + 1] - model.times[left]), 0, 1);
        for (let j = 0; j < stride; j++) {
          values[i * stride + j] = original[left * stride + j] * (1 - fraction)
            + original[(left + 1) * stride + j] * fraction;
        }
      }
      channels[name] = values;
    }

    // Move the periodic output correction to the same clock, using the original envelope and phase delay.
    // Keep only harmonics inside the stated output band at the new nominal frequency.
    const form = model.highForm.slice();
    const quadrature = new Float64Array(form.length);
    fft(form, quadrature);
    for (let i = 0; i < form.length; i++) {
      const hz = Math.min(i, form.length - i) * model.frequency * ratio;
      if (hz < 4000 || hz > 20000) form[i] = quadrature[i] = 0;
    }
    fft(form, quadrature, true);
    const correction = new Float64Array(model.size);
    for (let i = 0; i < model.highEnvelope.length; i++) {
      const n = model.additionStart + i;
      const phase = clock[n] - model.highDelay[i];
      const pos = (phase - Math.floor(phase)) * form.length;
      const left = Math.floor(pos);
      const fraction = pos - left;
      const carrier = form[left] * (1 - fraction) + form[(left + 1) % form.length] * fraction;
      correction[n] = model.highEnvelope[i] * carrier;
    }
    model.reverbSpectrum ||= spectrum(model.reverb, model.size);
    convolve(correction, new Float64Array(model.size), model.reverbSpectrum);
    model.pitched = { semitones, clock, times, ...channels, addition: correction };
    return model.pitched;
  }

  function resonatorSpectrum(model, offsets) {
    if (offsets.every(value => value === 0)) return model.originalResonator;
    if (model.editedResonator?.offsets.every((value, i) => value === offsets[i])) {
      return model.editedResonator;
    }
    const kernel = model.dryKernel.slice();
    for (const [index, [frequency, tau, cosine, sine]] of model.resonatorModes.entries()) {
      const frequencyOffset = offsets[index * 2], tauOffset = offsets[index * 2 + 1];
      if (!frequencyOffset && !tauOffset) continue;
      for (const [freq, decay, sign] of [[frequency, tau, -1],
        [frequency + frequencyOffset, tau + tauOffset, 1]]) {
        const radius = Math.exp(-1000 / (model.rate * decay));
        const angle = TAU * freq / model.rate;
        let weight = sign * (1 - radius);
        for (let n = 0; n < kernel.length; n++) {
          kernel[n] += weight * (cosine * Math.cos(angle * n) + sine * Math.sin(angle * n));
          weight *= radius;
        }
      }
    }
    const [real, imag] = spectrum(kernel, model.size);
    const response = responseDb([real, imag], model.rate);
    model.reverbSpectrum ||= spectrum(model.reverb, model.size);
    const [hr, hi] = model.reverbSpectrum;
    for (let i = 0; i < real.length; i++) {
      const r = real[i];
      real[i] = r * hr[i] - imag[i] * hi[i];
      imag[i] = r * hi[i] + imag[i] * hr[i];
    }
    model.editedResonator = { offsets, spectrum: [real, imag], response };
    return model.editedResonator;
  }

  function render(model, offsets, semitones = 0, resonatorOffsets = [0, 0, 0, 0, 0, 0]) {
    const { cubic, fft, resample } = globalThis.SaxTrajectoryDSP;
    const scheduled = pitchedSchedule(model, semitones);
    const frames = [];
    const pulses = new Float64Array(scheduled.times.length * PLOT);
    const driveOffset = offsets[SATURATION_OFFSET] ?? 0;
    const biasOffset = offsets[SATURATION_OFFSET + 1] ?? 0;
    for (let j = 0; j < scheduled.times.length; j++) {
      const [width, asymmetry, driveSquared, originalBias, gain, delay] = scheduled.controls.subarray(j * 6, j * 6 + 6);
      const a = 1 / width - 1;
      const raw = scheduled.atomFrames.slice(j * PART_SAMPLES, (j + 1) * PART_SAMPLES);
      for (let part = 0; part < PARTS; part++) {
        const offsetIndex = part * 3;
        const index = j * PARTS * 3 + offsetIndex;
        const partWidth = scheduled.partControls[index] + offsets[offsetIndex];
        const strength = scheduled.partControls[index + 1] + offsets[offsetIndex + 1];
        const shift = (scheduled.partControls[index + 2] + offsets[offsetIndex + 2]) * 64;
        const bend = (1 / partWidth - 1) * PART_SAMPLES / TAU;
        for (let i = 0; i < PART_SAMPLES; i++) {
          const phase = i - shift;
          const sample = phase + bend * Math.sin(TAU * (phase - model.partCenters[part]) / PART_SAMPLES);
          raw[i] += strength * cubic(model.parts[part], sample * FRAME / PART_SAMPLES);
        }
      }
      const expanded = resample(raw, FRAME);
      const real = new Float64Array(FRAME);
      const imag = new Float64Array(FRAME);
      const k = driveOffset
        ? clamp(Math.sqrt(driveSquared) + driveOffset, ...SATURATION_BOUNDS[0]) ** 2
        : driveSquared;
      const bias = clamp(originalBias + biasOffset, ...SATURATION_BOUNDS[1]);
      const drive = Math.sqrt(Math.max(k, 1e-6));
      const zero = Math.tanh(drive * bias);
      for (let i = 0; i < FRAME; i++) {
        const pos = i + a * model.sin[i] + asymmetry * model.cos[i];
        const left = Math.floor(pos);
        const frac = pos - left;
        const warped = expanded[left & (FRAME - 1)] * (1 - frac) + expanded[(left + 1) & (FRAME - 1)] * frac;
        if (i % 4 === 0) pulses[j * PLOT + i / 4] = warped;
        const x = warped / model.scale;
        real[i] = model.scale * (k < 1e-6
          ? x - k * (x ** 3 / 3 + bias * x * x + bias * bias * x)
          : (Math.tanh(drive * (x + bias)) - zero) / drive);
      }
      fft(real, imag);
      for (let i = 0; i < FRAME; i++) {
        const frequency = i <= FRAME / 2 ? i : i - FRAME;
        const angle = -TAU * delay * frequency / FRAME;
        const c = Math.cos(angle), s = Math.sin(angle), r = real[i];
        real[i] = r * c - imag[i] * s;
        imag[i] = r * s + imag[i] * c;
      }
      imag[FRAME / 2] = 0;
      fft(real, imag, true);
      for (let i = 0; i < FRAME; i++) real[i] *= gain;
      frames.push(real);
    }

    const real = new Float64Array(model.size);
    const imag = new Float64Array(model.size);
    for (let n = 0; n < model.clock.length; n++) {
      const phase = scheduled.clock[n];
      const floor = Math.floor(phase);
      let sum = 0, weight = 0;
      for (let center = floor; center <= floor + 1; center++) {
        const frame = frames[center - model.first];
        if (!frame) continue;
        const q = phase - center;
        const pos = (q + 1) * 512;
        const left = clamp(Math.floor(pos), 0, FRAME - 2);
        const fraction = pos - left;
        const hann = .5 * (1 + Math.cos(Math.PI * q));
        sum += hann * (frame[left] * (1 - fraction) + frame[left + 1] * fraction);
        weight += hann;
      }
      real[n] = sum / Math.max(weight, 1e-10);
    }
    const excitation = real.slice(0, model.clock.length);
    const resonator = resonatorSpectrum(model, resonatorOffsets);
    convolve(real, imag, resonator.spectrum);
    const output = real.slice(0, model.clock.length);
    for (let i = 0; i < output.length; i++) output[i] += scheduled.addition[i];
    return { pulses, excitation, output, response: resonator.response, pulsePeak: peak(pulses),
      excitationPeak: peak(excitation), outputPeak: peak(output) };
  }

  if (typeof module !== "undefined") {
    module.exports = { prepare, render, spectrogram };
    return;
  }

  if (typeof document === "undefined") {
    importScripts("sax_trajectory_editor_dsp.js?v=parts");
    let model;
    self.onmessage = ({ data }) => {
      if (data.spectrogram) {
        const { signal, rate, start, end } = data.spectrogram;
        const image = spectrogram(signal, rate, start, end);
        self.postMessage(image, [image.levels.buffer]);
        return;
      }
      if (data.model) model = prepare(data.model);
      const result = render(model, data.offsets, data.semitones, data.resonatorOffsets);
      self.postMessage(result, [result.pulses.buffer, result.excitation.buffer, result.output.buffer]);
    };
    return;
  }

  const panel = document.querySelector("#pulse-interactive");
  if (!panel) return;
  const workerURL = document.currentScript.src;
  const data = globalThis.saxArticlePulseData;
  const dsp = globalThis.SaxTrajectoryDSP;
  const pads = [...panel.querySelectorAll("[data-plane], [data-mode-plane], [data-saturation-plane]")];
  const focusNote = panel.querySelector("[data-focus-note]");
  const pitch = panel.querySelector("[data-excitation-note]");
  const fullRange = panel.querySelector("[data-full-range]");
  const sectionToggles = [...panel.querySelectorAll("[data-pulse-section]")];
  const neutralOffsets = new Array(SATURATION_OFFSET + 2).fill(0);
  const neutralModes = new Array(data.resonatorModes.length * 2).fill(0);
  const canvases = [...panel.querySelectorAll(".pulse-demo-grid canvas")];
  const waveformDetails = panel.querySelector("[data-waveform-details]");
  const responseCanvas = panel.querySelector("[data-resonator-response]");
  const spectrumDetails = panel.querySelector("[data-spectrum-details]");
  const spectrumWindow = panel.querySelector("#pulse-spectrum-window");
  const spectrumSlot = panel.querySelector("[data-spectrum-slot]");
  const spectrumPin = panel.querySelector("[data-spectrum-pin]");
  const spectrumHandle = panel.querySelector("[data-spectrum-handle]");
  const spectrumReturn = panel.querySelector("[data-spectrum-return]");
  const spectrumCanvas = panel.querySelector("[data-spectrogram]");
  const spectrumCursor = panel.querySelector("[data-spectrum-cursor]");
  const toggle = panel.querySelector("[data-play]");
  const sound = panel.querySelector("[data-sound]");
  const reset = panel.querySelector("[data-reset]");
  const status = panel.querySelector("[role=status]");
  const timeSlider = panel.querySelector("[data-time-slider]");
  const time = panel.querySelector("[data-time]");
  const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
  const locale = document.documentElement.lang === "en" ? "en" : "ru";
  const label = (en, ru) => locale === "en" ? en : ru;
  const units = { hz: label("Hz", "Гц"), ms: label("ms", "мс") };
  const format = new Intl.NumberFormat(locale, { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  const planeFormat = new Intl.NumberFormat(locale, { maximumFractionDigits: 3 });
  const times = dsp.decode(data.times);
  const clock = dsp.decode(data.clock);
  const sampleIndices = Float64Array.from(clock, (_, i) => i);
  const first = Math.max(data.first, Math.ceil(clock[data.start] + 1));
  const last = Math.min(data.first + times.length - 1, Math.floor(clock.at(-1) - 1));
  const start = times[first - data.first], end = times[last - data.first];
  const Audio = globalThis.AudioContext || globalThis.webkitAudioContext;
  const crossfade = .02;

  let playing = !reducedMotion.matches;
  let visible = false, started = false, pending = false, raf = 0, previousTime;
  let position = start, baseline, updated, renderedOffsets = neutralOffsets, requestedOffsets = neutralOffsets;
  let worker, localModel, activeOffsets, activePitch = 0, requestedPitch = 0, renderedPitch = 0;
  let activeModes = neutralModes, requestedModes = neutralModes, renderedModes = neutralModes;
  let visibleClock = clock;
  let seekingPointer = null;
  let audioContext, voice;
  let soundEnabled = false;
  let spectrumWorker, spectrumPending, shownSpectrum;
  let spectrumPinned = false, spectrumDrag = null;
  const spectrumVisible = () => spectrumPinned || spectrumDetails.open;

  const svgNS = "http://www.w3.org/2000/svg";
  const box = { left: 51, right: 263, top: 11, bottom: 194 };
  const noteNames = ["C", "C♯", "D", "D♯", "E", "F", "F♯", "G", "G♯", "A", "A♯", "B"];
  const notes = data.notePoints.map(({ midi, sections }) => ({
    midi,
    sections: Object.fromEntries(Object.entries(sections).map(([name, encoded]) =>
      [name, dsp.decode(encoded, "f32")])),
  }));
  for (const { midi } of notes) {
    const note = noteNames[midi % 12] + (Math.floor(midi / 12) - 1);
    focusNote.add(new Option(note + " · MIDI " + midi, midi));
    const hz = data.frequency * pitchRatio(midi - data.midi);
    pitch.add(new Option(note + " · " + planeFormat.format(Math.round(hz * 10) / 10) + " " + units.hz, midi));
  }
  focusNote.value = String(data.midi);
  pitch.value = String(data.midi);

  function svg(parent, tag, attributes, label) {
    const node = document.createElementNS(svgNS, tag);
    for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
    if (label) node.textContent = label;
    parent.append(node);
    return node;
  }

  function renderPoint(plane, [x, y]) {
    plane.point.setAttribute("cx", plane.x(x));
    plane.point.setAttribute("cy", plane.y(y));
    const text = plane.valueLabel(x, y);
    plane.output.textContent = text;
    plane.surface.setAttribute("aria-label", plane.label + ". " + text + ". " + label("Use the arrow keys to move the point.", "Перемещение стрелками."));
  }

  function drawScatter(ctx, points, index, xAt, yAt, phase, color, highlighted) {
    ctx.beginPath();
    for (let i = index * 2; i < points.length; i += 6) {
      const x = xAt(points[i]);
      const y = yAt(points[i + 1]);
      const size = highlighted ? 2.1 : 1.5;
      if (phase === "steady") {
        ctx.moveTo(x + size * .54, y);
        ctx.arc(x, y, size * .54, 0, TAU);
      } else if (phase === "attack") {
        ctx.moveTo(x, y - size);
        ctx.lineTo(x + size, y + size * .65);
        ctx.lineTo(x - size, y + size * .65);
        ctx.closePath();
      } else if (phase === "release") {
        ctx.moveTo(x - size, y);
        ctx.lineTo(x + size, y);
        ctx.moveTo(x, y - size);
        ctx.lineTo(x, y + size);
      } else {
        ctx.moveTo(x, y - size);
        ctx.lineTo(x + size, y);
        ctx.lineTo(x, y + size);
        ctx.lineTo(x - size, y);
        ctx.closePath();
      }
    }
    // Paint each collection once so nearly identical samples stay faint.
    ctx.globalAlpha = highlighted ? .56 : .20;
    ctx.strokeStyle = ctx.fillStyle = color;
    ctx.lineWidth = highlighted ? .95 : .72;
    if (phase === "steady" || phase === "attack") ctx.fill();
    else ctx.stroke();
  }

  const noteColor = midi => "hsl(" + ((midi - 49) * 137.5 % 360) + ", 40%, 46%)";
  const planes = pads.map(pad => {
    const resonator = pad.hasAttribute("data-mode-plane");
    const saturation = pad.hasAttribute("data-saturation-plane");
    const index = Number(resonator ? pad.dataset.modePlane : pad.dataset.plane);
    const surface = pad.querySelector("svg");
    const plane = { surface, output: pad.querySelector("output"), label: pad.querySelector("h4").textContent };
    const partAxes = [label("Part 2", "Часть 2"), label("Part 3", "Часть 3")];
    const axes = resonator ? [label("Frequency (Hz)", "Частота, Гц"), "τ, " + units.ms]
      : saturation ? ["Drive", "Bias"] : partAxes;
    plane.valueLabel = (x, y) => {
      if (resonator) return planeFormat.format(x) + " " + units.hz + " · τ " + planeFormat.format(y) + " " + units.ms;
      return axes[0] + " " + planeFormat.format(x) + " · " + axes[1] + " " + planeFormat.format(y);
    };
    const reference = resonator ? data.resonatorModes[index].slice(0, 2)
      : saturation ? data.saturationReference : data.reference[index];
    const indices = resonator ? [index * 2, index * 2 + 1]
      : saturation ? [SATURATION_OFFSET, SATURATION_OFFSET + 1] : [3 + index, 6 + index];
    const takes = resonator ? data.resonatorPoints.map(take => ({ ...take, coordinates: take.coordinates[index] }))
      : saturation ? data.saturationPoints : null;
    const coordinates = () => reference.map((value, axis) =>
      value + (resonator ? requestedModes : requestedOffsets)[indices[axis]]);
    const full = reference.map((ref, axis) => {
      if (saturation) return SATURATION_BOUNDS[axis];
      if (!resonator) return data.offsetLimits[index].map(offset => ref + offset);
      const values = takes.map(take => take.coordinates[axis]);
      const min = Math.min(ref, ...values), max = Math.max(ref, ...values);
      const margin = Math.max((max - min) * .08, axis ? .05 : 1);
      return [Math.max(axis ? .1 : 1, min - margin), max + margin];
    });

    plane.paint = () => {
      const phases = sectionToggles.filter(toggle => toggle.checked).map(toggle => toggle.dataset.pulseSection);
      const collections = takes ? [] : notes.flatMap(({ midi, sections }) =>
        phases.filter(phase => sections[phase]?.length > 0)
          .map(phase => ({ midi, phase, points: sections[phase] })));
      plane.bounds = takes ? full : full.map(([low, high], axis) => {
        const value = coordinates()[axis], ref = reference[axis];
        let min = fullRange.checked ? low : Math.min(value, ref);
        let max = fullRange.checked ? high : Math.max(value, ref);
        for (const { points } of collections) {
          for (let i = index * 2 + axis; i < points.length; i += 6) {
            min = Math.min(min, points[i]);
            max = Math.max(max, points[i]);
          }
        }
        const margin = Math.max((max - min) * .07, .003);
        return [min - margin, max + margin];
      });
      const [[xMin, xMax], [yMin, yMax]] = plane.bounds;
      plane.x = value => box.left + (box.right - box.left) * (value - xMin) / (xMax - xMin);
      plane.y = value => box.bottom - (box.bottom - box.top) * (value - yMin) / (yMax - yMin);
      surface.replaceChildren();
      const bounds = { x: box.left, y: box.top, width: box.right - box.left, height: box.bottom - box.top };
      svg(surface, "rect", { ...bounds, fill: "#fff", stroke: "#c8d7dd" });
      for (let tick = 0; tick <= 4; tick++) {
        const xValue = xMin + (xMax - xMin) * tick / 4;
        const yValue = yMin + (yMax - yMin) * tick / 4;
        const x = plane.x(xValue), y = plane.y(yValue);
        svg(surface, "line", { x1: x, x2: x, y1: box.top, y2: box.bottom, class: "pulse-plane-grid" });
        svg(surface, "line", { x1: box.left, x2: box.right, y1: y, y2: y, class: "pulse-plane-grid" });
        svg(surface, "text", { x, y: box.bottom + 15, "text-anchor": "middle" }, planeFormat.format(xValue));
        svg(surface, "text", { x: box.left - 5, y: y + 3, "text-anchor": "end" }, planeFormat.format(yValue));
      }
      svg(surface, "text", { x: 157, y: 229, "text-anchor": "middle" }, axes[0]);
      svg(surface, "text", { transform: "translate(10 101) rotate(-90)", "text-anchor": "middle" }, axes[1]);
      const selected = Number(focusNote.value);
      if (takes) {
        const order = [...takes.filter(take => take.midi !== selected), ...takes.filter(take => take.midi === selected)];
        for (const take of order) {
          const [x, y] = take.coordinates;
          const marker = svg(surface, "circle", { cx: plane.x(x), cy: plane.y(y),
            r: take.midi === selected ? 2.8 : 2, fill: noteColor(take.midi),
            opacity: take.midi === selected ? .82 : .42 });
          const name = noteNames[take.midi % 12] + (Math.floor(take.midi / 12) - 1);
          const title = name + " · MIDI " + take.midi + label(" · take ", " · тейк ") + take.take;
          svg(marker, "title", {}, title + " · " + plane.valueLabel(x, y));
        }
      } else {
        const scatter = svg(surface, "foreignObject", { ...bounds, "pointer-events": "none" });
        const canvas = document.createElement("canvas");
        canvas.width = bounds.width * 2;
        canvas.height = bounds.height * 2;
        canvas.style.width = bounds.width + "px";
        canvas.style.height = bounds.height + "px";
        canvas.setAttribute("aria-hidden", "true");
        scatter.append(canvas);
        const ctx = canvas.getContext("2d");
        ctx.scale(2, 2);
        for (const { midi, phase, points } of [...collections.filter(group => group.midi !== selected),
          ...collections.filter(group => group.midi === selected)]) {
          drawScatter(ctx, points, index, x => plane.x(x) - box.left, y => plane.y(y) - box.top,
            phase, noteColor(midi), midi === selected);
        }
      }
      const [baseX, baseY] = reference;
      svg(surface, "circle", { cx: plane.x(baseX), cy: plane.y(baseY), r: 6.5, fill: "none",
        stroke: "#607886", "stroke-width": 1.4, "pointer-events": "none" });
      plane.point = svg(surface, "circle", { r: 4.5, fill: "#ae4a18", stroke: "#fff",
        "stroke-width": 1.3, "pointer-events": "none" });
      renderPoint(plane, coordinates());
    };

    function move(x, y) {
      if (!baseline) return;
      const offsets = (resonator ? requestedModes : requestedOffsets).slice();
      for (const [axis, position] of [x, y].entries()) {
        const [min, max] = plane.bounds[axis];
        const value = clamp(position, Math.max(min, full[axis][0]), Math.min(max, full[axis][1]));
        offsets[indices[axis]] = value - reference[axis];
      }
      if (resonator) requestedModes = offsets;
      else requestedOffsets = offsets;
      renderPoint(plane, coordinates());
      calculateLatest();
    }

    function drag(event) {
      const transform = surface.getScreenCTM();
      if (!transform) return;
      const point = surface.createSVGPoint();
      point.x = event.clientX;
      point.y = event.clientY;
      const p = point.matrixTransform(transform.inverse());
      const [[xMin, xMax], [yMin, yMax]] = plane.bounds;
      move(xMin + (xMax - xMin) * (p.x - box.left) / (box.right - box.left),
        yMin + (yMax - yMin) * (box.bottom - p.y) / (box.bottom - box.top));
    }

    surface.addEventListener("pointerdown", event => {
      if (!baseline || event.button !== 0) return;
      event.preventDefault();
      surface.focus({ preventScroll: true });
      surface.setPointerCapture(event.pointerId);
      drag(event);
    });
    surface.addEventListener("pointermove", event => {
      if (surface.hasPointerCapture(event.pointerId)) drag(event);
    });
    surface.addEventListener("keydown", event => {
      const direction = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowDown: [0, -1], ArrowUp: [0, 1] }[event.key];
      if (!direction || !baseline) return;
      event.preventDefault();
      const scale = event.shiftKey ? .10 : .02;
      move(...coordinates().map((value, axis) =>
        value + direction[axis] * scale * (plane.bounds[axis][1] - plane.bounds[axis][0])));
    });
    plane.paint();
    return plane;
  });

  function drawPlot(canvas, original, edited, amplitude) {
    const box = canvas.getBoundingClientRect();
    if (!box.width || !box.height) return;
    const dpr = devicePixelRatio || 1;
    const width = Math.round(box.width * dpr), height = Math.round(box.height * dpr);
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, box.width, box.height);
    const left = 48, right = box.width - 15, top = 14, bottom = box.height - 24;
    const x = i => left + (right - left) * i / PLOT;
    const y = value => (top + bottom) / 2 - value / amplitude * (bottom - top) / 2;

    ctx.font = "11px system-ui, sans-serif";
    ctx.strokeStyle = "#d9e2e6";
    ctx.fillStyle = "#465d69";
    for (let i = 0; i <= 4; i++) {
      const px = x(i * PLOT / 4);
      ctx.beginPath();
      ctx.moveTo(px, top);
      ctx.lineTo(px, bottom);
      ctx.stroke();
      ctx.textAlign = "center";
      ctx.fillText(format.format(i / 2 - 1), px, bottom + 16);
    }
    for (const value of [-amplitude, 0, amplitude]) {
      ctx.strokeStyle = value ? "#d9e2e6" : "#9cabb3";
      ctx.beginPath();
      ctx.moveTo(left, y(value));
      ctx.lineTo(right, y(value));
      ctx.stroke();
      ctx.textAlign = "right";
      ctx.fillText(format.format(value), left - 5, y(value) + 4);
    }

    for (const [signal, color, dash, lineWidth] of [
      [edited, "#ae4a18", [], 2.6], [original, "#254f66", [5, 4], 1.55],
    ]) {
      ctx.strokeStyle = color;
      ctx.setLineDash(dash);
      ctx.lineWidth = lineWidth;
      ctx.beginPath();
      for (let i = 0; i < signal.length; i++) {
        if (i === 0) ctx.moveTo(x(i), y(signal[i]));
        else ctx.lineTo(x(i), y(signal[i]));
      }
      ctx.stroke();
    }
  }

  function drawResponse() {
    const { width, height } = responseCanvas.getBoundingClientRect();
    if (!baseline || !width || !height) return;
    const original = baseline.response;
    const edited = (updated || baseline).response;
    const dpr = devicePixelRatio || 1;
    responseCanvas.width = Math.round(width * dpr);
    responseCanvas.height = Math.round(height * dpr);
    const ctx = responseCanvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const left = 48, right = width - 20, top = 14, bottom = height - 45;
    const minimum = Math.floor(Math.min(-10, ...original, ...edited) / 10) * 10;
    const maximum = Math.ceil(Math.max(0, ...original, ...edited) / 10) * 10;
    const x = hz => left + Math.log(hz / RESPONSE_MIN_HZ) /
      Math.log(RESPONSE_MAX_HZ / RESPONSE_MIN_HZ) * (right - left);
    const y = db => bottom - (db - minimum) / (maximum - minimum) * (bottom - top);
    ctx.font = "11px system-ui, sans-serif";
    ctx.fillStyle = "#465d69";
    ctx.strokeStyle = "#d9e2e6";
    const frequencies = width < 500 ? [20, 100, 1000, 10000, 20000] :
      [20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000];
    ctx.textAlign = "center";
    for (const hz of frequencies) {
      const px = x(hz);
      ctx.beginPath();
      ctx.moveTo(px, top);
      ctx.lineTo(px, bottom);
      ctx.stroke();
      ctx.fillText(hz >= 1000 ? hz / 1000 + label("k", "к") : String(hz), px, bottom + 16);
    }
    ctx.fillText(label("Frequency (Hz)", "Частота, Гц"), (left + right) / 2, height - 7);
    ctx.textAlign = "right";
    for (let db = minimum; db <= maximum; db += 10) {
      const py = y(db);
      ctx.strokeStyle = db === 0 ? "#9cabb3" : "#d9e2e6";
      ctx.beginPath();
      ctx.moveTo(left, py);
      ctx.lineTo(right, py);
      ctx.stroke();
      ctx.fillText(String(db), left - 6, py + 4);
    }
    ctx.fillText(label("dB", "дБ"), left - 6, bottom + 16);
    for (const [values, color, dash, lineWidth] of [
      [edited, "#ae4a18", [], 2.6], [original, "#254f66", [5, 4], 1.55],
    ]) {
      ctx.strokeStyle = color;
      ctx.setLineDash(dash);
      ctx.lineWidth = lineWidth;
      ctx.beginPath();
      for (let i = 0; i < values.length; i++) {
        const px = left + (right - left) * i / (values.length - 1);
        if (i === 0) ctx.moveTo(px, y(values[i]));
        else ctx.lineTo(px, y(values[i]));
      }
      ctx.stroke();
    }
  }

  const spectrumColors = ["#14132a", "#413573", "#6c4e91", "#b9627b", "#e89462", "#fff2ad"];

  function spectrumRaster({ columns, rows, levels }) {
    const bitmap = document.createElement("canvas");
    bitmap.width = columns;
    bitmap.height = rows;
    const ctx = bitmap.getContext("2d");
    const image = ctx.createImageData(columns, rows);
    const stops = spectrumColors.map(color => color.slice(1).match(/../g).map(channel => parseInt(channel, 16)));
    const palette = Array.from({ length: 256 }, (_, i) => {
      const position = i * (stops.length - 1) / 255;
      const left = Math.min(stops.length - 2, Math.floor(position));
      const fraction = position - left;
      return [...stops[left].map((value, channel) => value + fraction * (stops[left + 1][channel] - value)), 255];
    });
    for (let i = 0; i < levels.length; i++) image.data.set(palette[levels[i]], i * 4);
    ctx.putImageData(image, 0, 0);
    return bitmap;
  }

  function drawSpectrum() {
    const { width, height } = spectrumCanvas.getBoundingClientRect();
    if (!spectrumVisible() || !width || !height) return;
    const dpr = devicePixelRatio || 1;
    spectrumCanvas.width = Math.round(width * dpr);
    spectrumCanvas.height = Math.round(height * dpr);
    const ctx = spectrumCanvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const left = 58, right = width - 58, top = 12, bottom = height - 40;
    const bitmap = shownSpectrum?.spectrumBitmap;
    if (bitmap) ctx.drawImage(bitmap, left, top, right - left, bottom - top);
    else {
      ctx.fillStyle = "#eff3f5";
      ctx.fillRect(left, top, right - left, bottom - top);
    }
    ctx.fillStyle = "#465d69";
    ctx.font = "11px system-ui, sans-serif";
    ctx.textAlign = "right";
    for (const hz of [80, 200, 500, 1000, 2000, 5000, 10000, 20000]) {
      const y = bottom - (bottom - top) * Math.log(hz / SPECTRUM_MIN_HZ) /
        Math.log(SPECTRUM_MAX_HZ / SPECTRUM_MIN_HZ);
      ctx.fillText(hz >= 1000 ? hz / 1000 + label("k", "к") : String(hz), left - 6, y + 3);
    }
    ctx.save();
    ctx.translate(13, (top + bottom) / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = "center";
    ctx.fillText(label("Frequency (Hz)", "Частота, Гц"), 0, 0);
    ctx.restore();
    ctx.textAlign = "center";
    const ticks = width < 450 ? 2 : 4;
    for (let tick = 0; tick <= ticks; tick++) {
      const u = tick / ticks;
      ctx.fillText(format.format((start + u * (end - start) - data.start) / data.rate),
        left + u * (right - left), bottom + 15);
    }
    ctx.fillText(label("Time (s)", "Время, с"), (left + right) / 2, height - 6);
    const bar = ctx.createLinearGradient(0, bottom, 0, top);
    spectrumColors.forEach((color, i) => bar.addColorStop(i / (spectrumColors.length - 1), color));
    ctx.fillStyle = bar;
    ctx.fillRect(right + 11, top, 9, bottom - top);
    ctx.fillStyle = "#465d69";
    ctx.textAlign = "left";
    for (const db of [SPECTRUM_FLOOR_DB, -60, -40, -20, 0]) {
      ctx.fillText(String(db), right + 23, bottom - (bottom - top) * (1 - db / SPECTRUM_FLOOR_DB) + 3);
    }
    ctx.fillText(label("dB", "дБ"), right + 23, bottom + 15);
  }

  function receiveSpectrum(image) {
    const result = spectrumPending;
    spectrumPending = null;
    if (result === (updated || baseline)) result.spectrumBitmap = spectrumRaster(image);
    updateSpectrum();
  }

  function updateSpectrum() {
    if (!spectrumVisible() || !baseline) return;
    const result = updated || baseline;
    spectrumCanvas.setAttribute("aria-busy", String(!result.spectrumBitmap));
    if (result.spectrumBitmap) {
      if (shownSpectrum !== result) {
        shownSpectrum = result;
        drawSpectrum();
      }
      return;
    }
    if (spectrumPending) return;
    spectrumPending = result;
    const input = { signal: result.output, rate: data.rate, start, end };
    const fallback = () => setTimeout(() => receiveSpectrum(spectrogram(input.signal, input.rate, input.start, input.end)), 0);
    if (spectrumWorker === undefined) {
      try {
        spectrumWorker = new Worker(workerURL);
        spectrumWorker.onmessage = ({ data }) => receiveSpectrum(data);
        spectrumWorker.onerror = () => {
          spectrumWorker.terminate();
          spectrumWorker = null;
          spectrumPending = null;
          updateSpectrum();
        };
      } catch {
        spectrumWorker = null;
      }
    }
    if (spectrumWorker) spectrumWorker.postMessage({ spectrogram: input });
    else fallback();
  }

  function drawWaveforms() {
    const phase = dsp.interp(sampleIndices, clock, position);
    const center = clamp(Math.round(phase), first, last);
    const frame = center - data.first;
    const current = updated || baseline;
    const editPhase = dsp.interp(sampleIndices, visibleClock, position);
    const editCenter = clamp(Math.round(editPhase), Math.max(data.first, Math.ceil(visibleClock[data.start] + 1)),
      Math.min(data.first + current.pulses.length / PLOT - 1, Math.floor(visibleClock.at(-1) - 1)));
    const pulse = ({ pulses }, index) => Array.from({ length: PLOT + 1 }, (_, i) =>
      pulses[index * PLOT + i % PLOT]
    );
    const phaseSamples = (signalClock, signalCenter) => Array.from({ length: PLOT + 1 }, (_, i) =>
      dsp.interp(signalClock, sampleIndices, signalCenter + 2 * i / PLOT - 1)
    );
    const referenceSamples = phaseSamples(clock, center);
    const editedSamples = visibleClock === clock ? referenceSamples : phaseSamples(visibleClock, editCenter);
    const window = (signal, samples) => samples.map(i => {
      const left = Math.floor(i), fraction = i - left;
      return signal[left] * (1 - fraction) + signal[Math.min(left + 1, signal.length - 1)] * fraction;
    });
    drawPlot(canvases[0], pulse(baseline, frame), pulse(current, editCenter - data.first),
      Math.max(baseline.pulsePeak, current.pulsePeak) * 1.06);
    drawPlot(canvases[1], window(baseline.excitation, referenceSamples), window(current.excitation, editedSamples),
      Math.max(baseline.excitationPeak, current.excitationPeak) * 1.06);
    drawPlot(canvases[2], window(baseline.output, referenceSamples), window(current.output, editedSamples),
      Math.max(baseline.outputPeak, current.outputPeak) * 1.06);
  }

  function draw() {
    if (!baseline) return;
    if (waveformDetails.open) drawWaveforms();
    timeSlider.value = (position - start) / (end - start);
    if (spectrumVisible()) spectrumCursor.style.left = (100 * Number(timeSlider.value)) + "%";
    time.textContent = format.format((position - data.start) / data.rate) + label(" s", " с");
    timeSlider.setAttribute("aria-valuetext", time.textContent);
  }

  function animate(now) {
    raf = 0;
    if (!playing || seekingPointer !== null || !visible || document.hidden || !baseline) {
      previousTime = undefined;
      return;
    }
    if (voice) {
      position = audioPosition();
    } else if (previousTime !== undefined) {
      position = start + (position - start + (now - previousTime) * data.rate / 2000) % (end - start);
    }
    previousTime = now;
    draw();
    raf = requestAnimationFrame(animate);
  }

  function audioPosition() {
    const elapsed = (audioContext.currentTime - voice.startTime) * data.rate;
    return start + (voice.startSample - start + elapsed) % (end - start);
  }

  function releaseVoice() {
    if (!voice) return;
    position = audioPosition();
    const now = audioContext.currentTime;
    const gain = voice.gain.gain;
    if (gain.cancelAndHoldAtTime) gain.cancelAndHoldAtTime(now);
    else {
      const level = gain.value;
      gain.cancelScheduledValues(now);
      gain.setValueAtTime(level, now);
    }
    gain.linearRampToValueAtTime(0, now + crossfade);
    voice.source.stop(now + crossfade);
    voice = undefined;
  }

  function updateAudio() {
    const shouldPlay = soundEnabled && audioContext?.state === "running" && playing && seekingPointer === null &&
      visible && !document.hidden && baseline;
    if (!shouldPlay) {
      releaseVoice();
      return;
    }
    const result = updated || baseline;
    if (voice?.result === result) return;
    releaseVoice();

    if (!result.audioBuffer) {
      result.audioBuffer = audioContext.createBuffer(1, result.output.length, data.rate);
      const samples = result.audioBuffer.getChannelData(0);
      const loopRamp = .01 * data.rate;
      const level = .55 / Math.max(baseline.outputPeak, 1e-9);
      for (let i = Math.ceil(start); i <= Math.floor(end); i++) {
        const fade = clamp(Math.min(i - start, end - i) / loopRamp, 0, 1);
        samples[i] = result.output[i] * level * fade;
      }
    }
    const source = audioContext.createBufferSource();
    const gain = audioContext.createGain();
    source.buffer = result.audioBuffer;
    source.loop = true;
    source.loopStart = start / data.rate;
    source.loopEnd = end / data.rate;
    source.connect(gain);
    gain.connect(audioContext.destination);
    source.onended = () => { source.disconnect(); gain.disconnect(); };
    const now = audioContext.currentTime;
    gain.gain.setValueAtTime(0, now);
    gain.gain.linearRampToValueAtTime(1, now + crossfade);
    const startSample = position >= end ? start : position;
    voice = { source, gain, result, startTime: now, startSample };
    source.start(now, startSample / data.rate);
  }

  function updatePlayback() {
    toggle.textContent = playing ? label("Pause", "Пауза") : label("Resume", "Продолжить");
    sound.textContent = soundEnabled ? label("Mute", "Выключить звук") : label("Listen to result", "Послушать результат");
    sound.setAttribute("aria-pressed", String(soundEnabled));
    updateAudio();
    if (playing && seekingPointer === null && visible && !document.hidden && baseline) {
      if (!raf) raf = requestAnimationFrame(animate);
    } else {
      cancelAnimationFrame(raf);
      raf = 0;
      previousTime = undefined;
    }
  }

  function received(result) {
    pending = false;
    if (!baseline) {
      baseline = result;
      panel.dataset.ready = "true";
      for (const control of [toggle, reset, pitch, timeSlider]) control.disabled = false;
      for (const { surface } of planes) surface.setAttribute("aria-disabled", "false");
      sound.disabled = !Audio;
      updatePlayback();
    } else if (activePitch === requestedPitch && activeOffsets.every((value, i) => value === requestedOffsets[i]) &&
      activeModes.every((value, i) => value === requestedModes[i])) {
      updated = result;
      renderedOffsets = activeOffsets;
      renderedModes = activeModes;
      if (renderedPitch !== activePitch) visibleClock = transposeClock(clock, data.first, activePitch);
      renderedPitch = activePitch;
    }
    updateAudio();
    draw();
    drawResponse();
    updateSpectrum();
    calculateLatest();
  }

  function failure() {
    pending = false;
    status.textContent = label("Could not render the plots. Refresh the page to try again.", "Не удалось рассчитать графики. Обновите страницу и попробуйте снова.");
  }

  function calculate(offsets, semitones, resonatorOffsets) {
    pending = true;
    activeOffsets = offsets;
    activePitch = semitones;
    activeModes = resonatorOffsets;
    if (worker) {
      worker.postMessage({ model: baseline ? null : data, offsets, semitones, resonatorOffsets });
    } else {
      setTimeout(() => {
        try {
          localModel ||= prepare(data);
          received(render(localModel, offsets, semitones, resonatorOffsets));
        } catch {
          failure();
        }
      }, 0);
    }
  }

  function calculateLatest() {
    if (!requestedPitch && requestedOffsets.every(value => value === 0) &&
      requestedModes.every(value => value === 0) && baseline) {
      updated = null;
      renderedOffsets = neutralOffsets;
      renderedModes = neutralModes;
      renderedPitch = 0;
      visibleClock = clock;
      status.textContent = "";
      updateAudio();
      draw();
      drawResponse();
      updateSpectrum();
    } else if (requestedPitch !== renderedPitch ||
      !requestedOffsets.every((value, i) => value === renderedOffsets[i]) ||
      !requestedModes.every((value, i) => value === renderedModes[i])) {
      status.textContent = label("Updating…", "Пересчёт…");
      if (!pending) calculate(requestedOffsets, requestedPitch, requestedModes);
    } else {
      status.textContent = "";
    }
  }

  function startDemo() {
    if (started) return;
    started = true;
    status.textContent = label("Loading plots…", "Загрузка графиков…");
    try {
      worker = new Worker(workerURL);
      worker.onmessage = ({ data }) => received(data);
      worker.onerror = () => {
        worker.terminate();
        worker = null;
        calculate(activeOffsets, activePitch, activeModes);
      };
    } catch {
      // Pages opened directly from disk may disallow workers.
    }
    calculate(neutralOffsets, 0, neutralModes);
  }

  for (const control of [focusNote, fullRange, ...sectionToggles]) {
    control.addEventListener("change", () => planes.forEach(plane => plane.paint()));
  }
  waveformDetails.addEventListener("toggle", () => {
    if (waveformDetails.open) draw();
  });
  function refreshSpectrum() {
    if (!spectrumVisible()) return;
    drawSpectrum();
    updateSpectrum();
    draw();
  }

  function pinSpectrum(pinned) {
    const focusInside = spectrumWindow.contains(document.activeElement);
    spectrumPinned = pinned;
    spectrumDrag = null;
    spectrumPin.setAttribute("aria-pressed", String(pinned));
    spectrumWindow.classList.toggle("is-floating", pinned);
    spectrumHandle.hidden = !pinned;
    if (pinned) panel.append(spectrumWindow);
    else {
      spectrumWindow.style.removeProperty("left");
      spectrumWindow.style.removeProperty("top");
      spectrumWindow.style.removeProperty("right");
      spectrumWindow.style.removeProperty("bottom");
      spectrumSlot.append(spectrumWindow);
      spectrumDetails.open = true;
      if (focusInside) spectrumPin.focus({ preventScroll: true });
    }
    refreshSpectrum();
  }

  function placeSpectrum(left, top) {
    const gap = 8;
    const headerBottom = document.getElementById("reading-status").getBoundingClientRect().bottom;
    const viewport = document.documentElement;
    const { width, height } = spectrumWindow.getBoundingClientRect();
    const maxLeft = Math.max(gap, viewport.clientWidth - width - gap);
    const maxTop = Math.max(gap, viewport.clientHeight - height - gap);
    spectrumWindow.style.left = clamp(left, gap, maxLeft) + "px";
    spectrumWindow.style.top = clamp(top, Math.min(maxTop, Math.max(gap, headerBottom + gap)), maxTop) + "px";
    spectrumWindow.style.right = "auto";
    spectrumWindow.style.bottom = "auto";
  }

  spectrumPin.addEventListener("click", () => pinSpectrum(!spectrumPinned));
  spectrumReturn.addEventListener("click", () => pinSpectrum(false));
  spectrumWindow.addEventListener("keydown", event => {
    if (event.key === "Escape" && spectrumPinned) pinSpectrum(false);
  });
  spectrumHandle.addEventListener("pointerdown", event => {
    if (spectrumDrag || event.button !== 0 || event.target.closest("button")) return;
    const { left, top } = spectrumWindow.getBoundingClientRect();
    spectrumDrag = { id: event.pointerId, x: event.clientX - left, y: event.clientY - top };
    spectrumHandle.setPointerCapture(event.pointerId);
  });
  spectrumHandle.addEventListener("pointermove", event => {
    if (spectrumDrag?.id !== event.pointerId) return;
    placeSpectrum(event.clientX - spectrumDrag.x, event.clientY - spectrumDrag.y);
  });
  spectrumHandle.addEventListener("lostpointercapture", () => { spectrumDrag = null; });
  window.addEventListener("resize", () => {
    if (!spectrumPinned || !spectrumWindow.style.left) return;
    const { left, top } = spectrumWindow.getBoundingClientRect();
    placeSpectrum(left, top);
  });
  spectrumDetails.addEventListener("toggle", refreshSpectrum);
  new ResizeObserver(drawSpectrum).observe(spectrumCanvas);
  pitch.addEventListener("change", () => {
    requestedPitch = Number(pitch.value) - data.midi;
    calculateLatest();
  });
  reset.addEventListener("click", () => {
    pitch.value = String(data.midi);
    requestedPitch = 0;
    requestedOffsets = neutralOffsets;
    requestedModes = neutralModes;
    planes.forEach(plane => plane.paint());
    calculateLatest();
  });
  timeSlider.addEventListener("pointerdown", event => {
    if (event.button !== 0 || seekingPointer !== null) return;
    seekingPointer = event.pointerId;
    updatePlayback();
  });
  function finishSeeking(event) {
    if (seekingPointer === null || (event.type !== "blur" && event.pointerId !== seekingPointer)) return;
    seekingPointer = null;
    updatePlayback();
  }
  window.addEventListener("pointerup", finishSeeking);
  window.addEventListener("pointercancel", finishSeeking);
  window.addEventListener("blur", finishSeeking);
  timeSlider.addEventListener("input", () => {
    const target = start + Number(timeSlider.value) * (end - start);
    releaseVoice();
    position = target;
    previousTime = undefined;
    updateAudio();
    draw();
  });
  toggle.addEventListener("click", () => {
    playing = !playing;
    updatePlayback();
  });
  sound.addEventListener("click", async () => {
    soundEnabled = !soundEnabled;
    if (soundEnabled) {
      try {
        audioContext ||= new Audio();
        playing = true;
        updatePlayback();
        await audioContext.resume();
      } catch {
        soundEnabled = false;
        status.textContent = label("Could not start audio playback.", "Не удалось включить звук.");
      }
    }
    updatePlayback();
  });
  reducedMotion.addEventListener("change", event => {
    if (event.matches) playing = false;
    updatePlayback();
  });
  document.addEventListener("visibilitychange", updatePlayback);
  new ResizeObserver(draw).observe(panel);
  new ResizeObserver(drawResponse).observe(responseCanvas);
  new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting;
    if (visible) startDemo();
    else soundEnabled = false;
    updatePlayback();
  }).observe(panel);
})();
