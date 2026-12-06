// Node.js event loop ordering: run with `node event_loop_order.js`
const fs = require('fs');
const log = [];
const t0 = process.hrtime.bigint();
const ms = () => Number(process.hrtime.bigint() - t0) / 1e6;

console.log('1. sync: script start');
setTimeout(() => console.log('6. timers phase: setTimeout 0'), 0);
setImmediate(() => console.log('7. check phase: setImmediate'));
Promise.resolve().then(() => console.log('4. microtask: promise.then'));
process.nextTick(() => console.log('3. nextTick queue (runs before promise microtasks)'));
queueMicrotask(() => console.log('5. microtask: queueMicrotask'));

fs.readFile(__filename, () => {
  // Inside an I/O callback (poll phase), setImmediate always beats setTimeout(0)
  setTimeout(() => console.log('9. after I/O: setTimeout 0'), 0);
  setImmediate(() => console.log('8. after I/O: setImmediate (check phase comes next)'));
});
console.log('2. sync: script end');

// Blocking the loop: a timer due in 10 ms fires late because the main thread is busy
setTimeout(() => {
  const due = ms();
  setTimeout(() => console.log(`10. timer due at +10ms fired at +${(ms() - due).toFixed(0)}ms (blocked by 200ms of sync work)`), 10);
  const end = Date.now() + 200; while (Date.now() < end) {}   // simulate CPU-bound work on the main thread
}, 50);

// The libuv threadpool (default 4 threads): 8 pbkdf2 jobs finish in two waves
const crypto = require('crypto');
setTimeout(() => {
  const start = Date.now(); const done = [];
  for (let i = 0; i < 8; i++) crypto.pbkdf2('pw', 'salt', 200000, 64, 'sha512', () => {
    done.push(Date.now() - start);
    if (done.length === 8) console.log(`11. 8 pbkdf2 jobs on UV_THREADPOOL_SIZE=${process.env.UV_THREADPOOL_SIZE || 4}: finish times (ms) ${done.join(', ')}`);
  });
}, 400);
