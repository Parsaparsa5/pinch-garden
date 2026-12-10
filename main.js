import { HandLandmarker, FilesetResolver } from 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs';

// ---------- hand tracking model ----------
const vision = await FilesetResolver.forVisionTasks('https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm');
const hands = await HandLandmarker.createFromOptions(vision, {
  baseOptions: {
    modelAssetPath: 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task',
    delegate: 'GPU',
  },
  runningMode: 'VIDEO',
  numHands: 2,
});

// ---------- camera ----------
const video = document.getElementById('video');
video.srcObject = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } });
await video.play();

// ---------- full-screen, sharp canvas ----------
const canvas = document.getElementById('canvas');
const ctx = canvas.getContext('2d');
let W, H;                       // screen size in CSS pixels
let vx, vy, vw, vh;             // where the video sits on screen (cover, like a phone camera)

function resize() {
  const dpr = Math.min(window.devicePixelRatio || 1, 1.5);  // sharp but not too heavy
  W = innerWidth; H = innerHeight;
  canvas.width = W * dpr; canvas.height = H * dpr;   // real pixels = sharp
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);            // so we can keep drawing in CSS pixels

  const scale = Math.max(W / video.videoWidth, H / video.videoHeight); // fill screen, crop edges
  vw = video.videoWidth * scale; vh = video.videoHeight * scale;
  vx = (W - vw) / 2; vy = (H - vh) / 2;
}
resize();
addEventListener('resize', resize);

// hand point (0..1 in the video) -> screen position (mirrored)
const toScreen = p => [vx + (1 - p.x) * vw, vy + p.y * vh];

// ---------- emoji cache (big + crisp, drawn smaller) ----------
const emojiCache = {};
function emojiImage(e) {
  if (!emojiCache[e]) {
    const c = document.createElement('canvas');
    c.width = c.height = 96;
    const g = c.getContext('2d');
    g.font = '76px serif';
    g.textAlign = 'center';
    g.textBaseline = 'middle';
    g.fillText(e, 48, 54);
    emojiCache[e] = c;
  }
  return emojiCache[e];
}

// ---------- flowers ----------
const flowers = [];
const EMOJI = ['🌹', '🌷', '🌸', '🌻', '🪷', '🌿', '💎', '🪻'];
const STEM_COLORS = ['#ff9ec7', '#c9a7ff', '#8fd8ff', '#ffd77a', '#9be59b'];
const pick = arr => arr[Math.floor(Math.random() * arr.length)];
const FLOWER_SIZE = 30;

function plantFlower(x, y, emoji) {
  if (flowers.length > 200) flowers.shift();
  flowers.push({
    x, y,
    born: performance.now(),
    emoji: emoji || pick(EMOJI),
    color: pick(STEM_COLORS),
    bend: (Math.random() - 0.5) * 50,
  });
  playNote(x);
  if (Math.random() < 0.3) spawnButterfly(x, y);
}

// bouncy "pop": overshoots a little past 1, then settles
const easeOutBack = t => 1 + 2.7 * (t - 1) ** 3 + 1.7 * (t - 1) ** 2;
const clamp01 = t => Math.max(0, Math.min(1, t));

function drawFlower(f) {
  const age = (performance.now() - f.born) / 1000;
  const grow = 1 - (1 - clamp01(age / 0.45)) ** 3;     // stem: fast then slow (0.45 s)
  const topY = H - (H - f.y) * grow;

  // thin stem from the bottom edge
  ctx.strokeStyle = f.color;
  ctx.lineWidth = 2;
  ctx.lineCap = 'round';
  ctx.beginPath();
  ctx.moveTo(f.x + f.bend, H);
  ctx.quadraticCurveTo(f.x - f.bend, (H + topY) / 2, f.x, topY);
  ctx.stroke();

  // flower pops in once the stem arrives
  const pop = easeOutBack(clamp01((age - 0.35) / 0.35));
  if (pop <= 0) return;
  const s = FLOWER_SIZE * pop;
  ctx.drawImage(emojiImage(f.emoji), f.x - s / 2, topY - s / 2, s, s);
}

// ---------- butterflies ----------
const butterflies = [];

function spawnButterfly(x, y) {
  butterflies.push({
    x, y,
    vx: (Math.random() - 0.5) * 2,
    vy: -0.6 - Math.random(),
    phase: Math.random() * 6,
  });
}

function drawButterfly(b) {
  b.phase += 0.15;
  b.x += b.vx + Math.sin(b.phase * 0.5) * 1.5;
  b.y += b.vy;
  const flap = Math.abs(Math.sin(b.phase * 2));

  ctx.save();
  ctx.translate(b.x, b.y);
  ctx.scale(0.3 + 0.7 * flap, 1);
  ctx.drawImage(emojiImage('🦋'), -13, -13, 26, 26);
  ctx.restore();
}

// ---------- sound ----------
const audio = new AudioContext();
addEventListener('click', () => audio.resume());

const SCALE = [261.6, 293.7, 329.6, 392.0, 440.0, 523.3]; // C D E G A C

let lastNote = 0;
function playNote(x) {
  if (audio.currentTime - lastNote < 0.12) return;
  lastNote = audio.currentTime;
  const i = Math.floor(x / W * SCALE.length);
  const freq = SCALE[Math.max(0, Math.min(i, SCALE.length - 1))];

  const osc = audio.createOscillator();
  const gain = audio.createGain();
  osc.type = 'triangle';
  osc.frequency.value = freq;
  gain.gain.setValueAtTime(0.3, audio.currentTime);
  gain.gain.exponentialRampToValueAtTime(0.001, audio.currentTime + 1.2);
  osc.connect(gain).connect(audio.destination);
  osc.start();
  osc.stop(audio.currentTime + 1.2);
}

// ---------- pinch detection ----------
const FINGERS = [8, 12, 16, 20];
const FINGER_EMOJI = { 8: '🌹', 12: '🌻', 16: '🌸', 20: '🪷' };
const pinched = {};

function checkPinches(hand, i) {
  const d = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
  const size = d(hand[0], hand[9]);

  for (const f of FINGERS) {
    const gap = d(hand[4], hand[f]) / size;
    const key = i + '-' + f;

    if (gap < 0.25 && pinched[key] === false) {
      pinched[key] = true;
      const [x, y] = toScreen(hand[f]);
      plantFlower(x, y, FINGER_EMOJI[f]);
    } else if (gap > 0.4) {
      pinched[key] = false;
    }
  }
}

// ---------- main loop ----------
let lastVideoTime = -1;
let result = { landmarks: [] };

function loop() {
  // 1. camera, mirrored, filling the screen
  ctx.save();
  ctx.translate(W, 0); ctx.scale(-1, 1);
  ctx.drawImage(video, vx, vy, vw, vh);
  ctx.restore();

  // 2. hand tracking on new camera frames only
  if (video.currentTime !== lastVideoTime) {
    lastVideoTime = video.currentTime;
    result = hands.detectForVideo(video, performance.now());
  }

  // 3. forget hands that left
  for (const k in pinched) {
    if (Number(k[0]) >= result.landmarks.length) delete pinched[k];
  }

  // 4. pinches
  result.landmarks.forEach(checkPinches);

  // 5. flowers
  flowers.forEach(drawFlower);

  // 6. butterflies
  for (let k = butterflies.length - 1; k >= 0; k--) {
    drawButterfly(butterflies[k]);
    if (butterflies[k].y < -40) butterflies.splice(k, 1);
  }

  requestAnimationFrame(loop);
}
loop();