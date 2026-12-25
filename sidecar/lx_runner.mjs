// LX Music (洛雪音乐) 官方公开自定义源 User API 兼容宿主执行器
// 严格按照 LX Music 文档规范提供 globalThis.lx (EVENT_NAMES, on, send, request, utils, currentScriptInfo)
import crypto from 'node:crypto';
import fs from 'node:fs';
import http from 'node:http';
import https from 'node:https';
import readline from 'node:readline';
import vm from 'node:vm';
import zlib from 'node:zlib';

const RESULT_PREFIX = '__LX_RUNNER_RESULT__';

function emitResult(obj) {
  process.stdout.write(`\n${RESULT_PREFIX}${JSON.stringify(obj)}\n`);
}

function decompressBody(buffer, encoding) {
  const enc = String(encoding || '').toLowerCase().trim();
  if (!enc || enc === 'identity') return buffer;
  try {
    if (enc.includes('gzip')) return zlib.gunzipSync(buffer);
    if (enc.includes('deflate')) return zlib.inflateSync(buffer);
    if (enc.includes('br')) return zlib.brotliDecompressSync(buffer);
  } catch {
    return buffer;
  }
  return buffer;
}

function doHttpRequest(urlStr, options, callback, redirectCount = 0) {
  if (typeof options === 'function') {
    callback = options;
    options = {};
  }
  options = options || {};
  const cb = typeof callback === 'function' ? callback : () => {};

  let cancelled = false;
  let activeReq = null;
  const handle = {
    cancel() {
      cancelled = true;
      if (activeReq) {
        try { activeReq.destroy(); } catch {}
      }
    },
  };

  let parsedUrl;
  try {
    parsedUrl = new URL(urlStr);
  } catch (err) {
    queueMicrotask(() => cb(err, null, null));
    return handle;
  }

  const method = String(options.method || 'GET').toUpperCase();
  const headers = Object.assign(
    {
      'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
      'Accept-Encoding': 'gzip, deflate',
    },
    options.headers || {}
  );

  let payload = null;
  if (options.form && typeof options.form === 'object') {
    const params = new URLSearchParams();
    for (const [k, v] of Object.entries(options.form)) {
      if (v !== undefined && v !== null) params.append(k, String(v));
    }
    payload = Buffer.from(params.toString(), 'utf8');
    if (!Object.keys(headers).some((k) => k.toLowerCase() === 'content-type')) {
      headers['Content-Type'] = 'application/x-www-form-urlencoded';
    }
  } else if (options.body !== undefined && options.body !== null) {
    if (Buffer.isBuffer(options.body)) {
      payload = options.body;
    } else if (typeof options.body === 'object') {
      payload = Buffer.from(JSON.stringify(options.body), 'utf8');
      if (!Object.keys(headers).some((k) => k.toLowerCase() === 'content-type')) {
        headers['Content-Type'] = 'application/json';
      }
    } else {
      payload = Buffer.from(String(options.body), 'utf8');
    }
  }

  if (payload && !Object.keys(headers).some((k) => k.toLowerCase() === 'content-length')) {
    headers['Content-Length'] = String(payload.length);
  }

  const lib = parsedUrl.protocol === 'https:' ? https : http;
  const timeoutMs = Number(options.timeout) > 0 ? Number(options.timeout) : 12000;

  let finished = false;
  const done = (err, resp, body) => {
    if (finished || cancelled) return;
    finished = true;
    cb(err, resp, body);
  };

  activeReq = lib.request(
    parsedUrl,
    { method, headers, timeout: timeoutMs },
    (res) => {
      const statusCode = res.statusCode || 0;
      const location = res.headers.location;
      if (
        location &&
        [301, 302, 303, 307, 308].includes(statusCode) &&
        redirectCount < 5 &&
        options.follow_max !== 0
      ) {
        res.resume();
        let nextUrl;
        try {
          nextUrl = new URL(location, parsedUrl).toString();
        } catch (err) {
          return done(err, null, null);
        }
        const nextOpts = Object.assign({}, options);
        if (statusCode === 303) {
          nextOpts.method = 'GET';
          delete nextOpts.body;
          delete nextOpts.form;
        }
        doHttpRequest(nextUrl, nextOpts, done, redirectCount + 1);
        return;
      }

      const chunks = [];
      res.on('data', (chunk) => chunks.push(chunk));
      res.on('end', () => {
        const rawBuf = decompressBody(Buffer.concat(chunks), res.headers['content-encoding']);
        const rawText = rawBuf.toString('utf8');
        let parsedBody = rawText;
        if (options.binary) {
          parsedBody = rawBuf;
        } else {
          const trimmed = rawText.trim();
          if (
            (trimmed.startsWith('{') && trimmed.endsWith('}')) ||
            (trimmed.startsWith('[') && trimmed.endsWith(']'))
          ) {
            try {
              parsedBody = JSON.parse(trimmed);
            } catch {
              parsedBody = rawText;
            }
          }
        }
        const respObj = {
          statusCode,
          statusMessage: res.statusMessage || '',
          headers: res.headers,
          body: parsedBody,
          raw: rawBuf,
        };
        done(null, respObj, parsedBody);
      });
      res.on('error', (err) => done(err, null, null));
    }
  );

  activeReq.on('timeout', () => {
    activeReq.destroy(new Error(`Request timeout (${timeoutMs}ms)`));
  });
  activeReq.on('error', (err) => done(err, null, null));

  if (payload) {
    activeReq.write(payload);
  }
  activeReq.end();
  return handle;
}

function buildLxUtils() {
  return {
    buffer: {
      from: (...args) => Buffer.from(...args),
      bufToString: (buf, format = 'utf8') => Buffer.from(buf).toString(format),
    },
    crypto: {
      aesEncrypt(buffer, mode, key, iv) {
        const buf = Buffer.isBuffer(buffer) ? buffer : Buffer.from(String(buffer), 'utf8');
        const keyBuf = Buffer.isBuffer(key) ? key : Buffer.from(String(key), 'utf8');
        const ivBuf = iv === undefined || iv === null ? Buffer.alloc(0) : (Buffer.isBuffer(iv) ? iv : Buffer.from(String(iv), 'utf8'));
        const cipher = crypto.createCipheriv(String(mode), keyBuf, ivBuf);
        return Buffer.concat([cipher.update(buf), cipher.final()]);
      },
      md5(str) {
        return crypto.createHash('md5').update(String(str)).digest('hex');
      },
      randomBytes(size) {
        return crypto.randomBytes(Number(size) || 16);
      },
      rsaEncrypt(buffer, key) {
        const buf = Buffer.isBuffer(buffer) ? buffer : Buffer.from(String(buffer), 'utf8');
        return crypto.publicEncrypt(
          { key: String(key), padding: crypto.constants.RSA_NO_PADDING },
          buf
        );
      },
    },
    zlib: {
      inflate(buffer) {
        return new Promise((resolve, reject) => {
          const buf = Buffer.isBuffer(buffer) ? buffer : Buffer.from(buffer);
          zlib.inflate(buf, (err, res) => (err ? reject(err) : resolve(res)));
        });
      },
      deflate(buffer) {
        return new Promise((resolve, reject) => {
          const buf = Buffer.isBuffer(buffer) ? buffer : Buffer.from(buffer);
          zlib.deflate(buf, (err, res) => (err ? reject(err) : resolve(res)));
        });
      },
    },
  };
}

const loadedScripts = new Map();

async function ensureScriptLoaded(scriptPath, rawInfo, initTimeoutMs = 8000) {
  const stat = fs.statSync(scriptPath);
  const cacheKey = `${scriptPath}:${stat.mtimeMs}:${stat.size}`;
  const cached = loadedScripts.get(cacheKey);
  if (cached) return cached;

  const rawScript = fs.readFileSync(scriptPath, 'utf8');
  const scriptInfo = Object.assign(
    { name: '', description: '', version: '', author: '', homepage: '' },
    rawInfo || {},
    { rawScript }
  );

  const EVENT_NAMES = {
    request: 'request',
    inited: 'inited',
    updateAlert: 'updateAlert',
  };

  let requestHandler = null;
  let updateAlert = null;
  let resolveInited;
  const initedPromise = new Promise((resolve) => {
    resolveInited = resolve;
  });

  const lxObj = {
    version: '2.0.0',
    env: 'desktop',
    EVENT_NAMES,
    currentScriptInfo: scriptInfo,
    utils: buildLxUtils(),
    request: doHttpRequest,
    on(eventName, handler) {
      if (eventName === EVENT_NAMES.request && typeof handler === 'function') {
        requestHandler = handler;
      }
      return Promise.resolve();
    },
    send(eventName, data) {
      if (eventName === EVENT_NAMES.inited) {
        resolveInited(data || {});
      } else if (eventName === EVENT_NAMES.updateAlert) {
        updateAlert = data || null;
      }
      return Promise.resolve();
    },
  };

  const noop = () => {};
  const silentConsole = {
    log: noop, info: noop, warn: noop, error: noop, debug: noop,
    trace: noop, dir: noop, table: noop, group: noop, groupCollapsed: noop,
    groupEnd: noop, time: noop, timeEnd: noop, timeLog: noop, count: noop,
    countReset: noop, assert: noop, clear: noop,
  };

  const sandbox = {
    lx: lxObj,
    console: silentConsole,
    Buffer,
    URL,
    URLSearchParams,
    TextEncoder,
    TextDecoder,
    setTimeout,
    clearTimeout,
    setInterval,
    clearInterval,
    atob: globalThis.atob,
    btoa: globalThis.btoa,
    fetch: globalThis.fetch,
    Promise,
  };
  sandbox.globalThis = sandbox;
  sandbox.window = sandbox;
  sandbox.self = sandbox;

  const ctx = vm.createContext(sandbox);
  vm.runInContext(rawScript, ctx, { filename: scriptPath, timeout: 8000 });

  const initData = await Promise.race([
    initedPromise,
    new Promise((_, reject) =>
      setTimeout(() => reject(new Error('自定义源初始化超时（未收到 EVENT_NAMES.inited 事件）')), initTimeoutMs)
    ),
  ]);

  if (initData && initData.status === false) {
    throw new Error(initData.message || '自定义源初始化失败（status=false）');
  }

  const sources = (initData && (initData.sources || (initData.data && initData.data.sources))) || {};
  const entry = { sources, updateAlert, requestHandler };
  // 移除该脚本旧版本缓存
  for (const k of Array.from(loadedScripts.keys())) {
    if (k.startsWith(`${scriptPath}:`)) loadedScripts.delete(k);
  }
  loadedScripts.set(cacheKey, entry);
  return entry;
}

async function handleRequest(req) {
  const scriptPath = req.scriptPath;
  const initTimeoutMs = Number(req.initTimeoutMs) > 0 ? Number(req.initTimeoutMs) : 8000;
  let loaded;
  try {
    loaded = await ensureScriptLoaded(scriptPath, req.scriptInfo, initTimeoutMs);
  } catch (err) {
    return { ok: false, error: err && err.message ? err.message : String(err) };
  }

  const { sources, updateAlert, requestHandler } = loaded;
  const mode = req.mode || 'init';

  if (mode === 'init') {
    return {
      ok: true,
      sources,
      updateAlert,
      hasRequestHandler: typeof requestHandler === 'function',
    };
  }

  if (typeof requestHandler !== 'function') {
    return { ok: false, error: '该自定义源未注册 EVENT_NAMES.request 处理函数', sources, updateAlert };
  }

  const sourceKey = String(req.source || '');
  const musicInfo = req.musicInfo || {};
  const perQualityTimeoutMs = Number(req.timeoutMs) > 0 ? Number(req.timeoutMs) : 6500;

  if (mode === 'musicUrl') {
    const srcCfg = sources[sourceKey] || {};
    const declaredQualities = Array.isArray(srcCfg.qualitys) && srcCfg.qualitys.length
      ? srcCfg.qualitys
      : ['320k', '128k', 'flac'];
    const preferred = Array.isArray(req.qualities) && req.qualities.length
      ? req.qualities
      : ['320k', '128k', 'flac', 'flac24bit'];
    const tryOrder = [];
    for (const q of preferred) {
      if (declaredQualities.includes(q) && !tryOrder.includes(q)) tryOrder.push(q);
    }
    for (const q of declaredQualities) {
      if (!tryOrder.includes(q)) tryOrder.push(q);
    }

    let lastErr = '';
    for (const q of tryOrder) {
      try {
        const res = await Promise.race([
          Promise.resolve(requestHandler({ source: sourceKey, action: 'musicUrl', info: { type: q, musicInfo } })),
          new Promise((_, reject) => setTimeout(() => reject(new Error(`获取 ${q} 音频链接超时`)), perQualityTimeoutMs)),
        ]);
        const url = typeof res === 'string' ? res.trim() : (res && typeof res.url === 'string' ? res.url.trim() : '');
        if (url && /^https?:\/\//i.test(url)) {
          return { ok: true, url, quality: q, updateAlert };
        }
        lastErr = `音源未返回有效播放地址 (${q})`;
      } catch (err) {
        lastErr = err && err.message ? err.message : String(err);
      }
    }
    return { ok: false, error: lastErr || '未能从该音源获取音频链接', updateAlert };
  }

  if (mode === 'lyric') {
    try {
      const res = await Promise.race([
        Promise.resolve(requestHandler({ source: sourceKey, action: 'lyric', info: { musicInfo } })),
        new Promise((_, reject) => setTimeout(() => reject(new Error('获取歌词超时')), Math.max(6000, perQualityTimeoutMs))),
      ]);
      if (typeof res === 'string') {
        return { ok: true, lyric: res, tlyric: '', rlyric: '', lxlyric: '', updateAlert };
      }
      if (res && typeof res === 'object') {
        return {
          ok: true,
          lyric: String(res.lyric || ''),
          tlyric: String(res.tlyric || ''),
          rlyric: String(res.rlyric || ''),
          lxlyric: String(res.lxlyric || ''),
          updateAlert,
        };
      }
      return { ok: false, error: '音源未返回有效歌词', updateAlert };
    } catch (err) {
      return { ok: false, error: err && err.message ? err.message : String(err), updateAlert };
    }
  }

  return { ok: false, error: `未知执行模式: ${mode}` };
}

async function runDaemon() {
  process.stdout.write(`${RESULT_PREFIX}${JSON.stringify({ type: 'ready' })}\n`);
  const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
  rl.on('line', (line) => {
    const trimmed = line.trim();
    if (!trimmed) return;
    let req;
    try {
      req = JSON.parse(trimmed);
    } catch {
      return;
    }
    if (req.type === 'shutdown') {
      process.exit(0);
    }
    const reqId = req.id;
    handleRequest(req)
      .then((res) => {
        process.stdout.write(`${RESULT_PREFIX}${JSON.stringify(Object.assign({ id: reqId }, res))}\n`);
      })
      .catch((err) => {
        process.stdout.write(
          `${RESULT_PREFIX}${JSON.stringify({ id: reqId, ok: false, error: err && err.message ? err.message : String(err) })}\n`
        );
      });
  });
  rl.on('close', () => process.exit(0));
}

async function main() {
  const arg = process.argv[2];
  if (arg === '--daemon') {
    await runDaemon();
    return;
  }
  if (!arg) {
    emitResult({ ok: false, error: 'Missing request file argument' });
    process.exit(1);
  }
  const req = JSON.parse(fs.readFileSync(arg, 'utf8'));
  const res = await handleRequest(req);
  emitResult(res);
  process.exit(0);
}

main().catch((err) => {
  emitResult({ ok: false, error: err && err.message ? err.message : String(err) });
  process.exit(0);
});
