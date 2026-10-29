// ws_client.js — WebSocket kliens a TV chart-hoz (Zygote crash fix)
//
// EZ A ZYGOTE CRASH VÉGSŐ FIXE. A JS saját kontextusában nyit WebSocket-et
// (böngésző natív hálózat, NEM Python→Chromium IPC), és az onmessage handler
// frissíti a chartot. A Python on_data() NEM hív run_script()-et tick-enként.
//
// IPC profil: 1× run_script (injektálás) → utána 0 IPC/tick.
// Betöltés: tv_chart_standalone.py _inject_ws_client() → open().read()
// Config: __CONFIG__ placeholder → JSON {chartId, lineMap, wsUrl}

(function() {
    var CFG = __CONFIG__;
    var chartId = CFG.chartId;      // "window.xxxxxxxx" — chart series
    var lineMap = CFG.lineMap;      // {bid, res_micro, ..., pos_long:[], ...}
    var wsUrl = CFG.wsUrl;          // "ws://127.0.0.1:8765"

    // Price cache — csak ár-változás esetén updatePoints (IPC-optimalizált)
    var pcBid = 0, pcSr = {}, pcPos = {}, pcPend = {};
    var lastTime = 0;  // új bar detektálás (window._nBars auto-scroll)

    // === syncLines: pozíció/pending vonalak rejtése/megjelenítése ===
    // Bezárult pozíció: ár → 0 = elrejtés EGYSZER (cache=null).
    // Új pozíció: 0 → ár = megjelenítés EGYSZER (csak ár-változás).
    function syncLines(lineIds, newVals, cache, prefix) {
        var newIdx = new Set();
        for (var i = 0; i < newVals.length; i++) newIdx.add(i);
        for (var i = 0; i < lineIds.length; i++) {
            var key = prefix + i;
            if (!newIdx.has(i) && cache[key] != null) {
                if (lineIds[i]) window[lineIds[i]].updatePoints({price: 0.0});
                cache[key] = null;
            }
        }
        for (var i = 0; i < newVals.length; i++) {
            var key = prefix + i;
            if (cache[key] !== newVals[i]) {
                if (lineIds[i]) window[lineIds[i]].updatePoints({price: newVals[i]});
                cache[key] = newVals[i];
            }
        }
    }

    // === handleMessage: WS üzenet → chart frissítés ===
    function handleMessage(event) {
        try {
            var msg = JSON.parse(event.data);
            if (msg.type !== 'update') return;
            var d = msg.data;

            // 1) Candle update (epoch másodperc — kompatibilis a history-val)
            // CSAK M1 módban frissítjük a candle-t! Ha a chart M5/M15/etc
            // módban van, az M1 time "szemét" bar-okat adna hozzá. A Python
            // _change_timeframe beállítja window._tf_key-t.
            var epoch = d.timestamp_epoch;
            if (!epoch) return;
            var tfKey = window._tf_key || '1m';
            if (tfKey !== '1m') return;  // aggregált timeframe — JS nem frissít
            var chartObj = window[chartId];
            if (chartObj && chartObj.series) {
                chartObj.series.update({time: epoch, open: d.open, high: d.high, low: d.low, close: d.close});
                if (lastTime !== 0 && epoch !== lastTime) {
                    window._nBars = (window._nBars || 0) + 1;
                }
                lastTime = epoch;
            }

            // 2) Bid vonal (price cache)
            var bid = d.bid || d.price;
            if (bid > 0 && pcBid !== bid) {
                if (lineMap.bid) window[lineMap.bid].updatePoints({price: bid});
                pcBid = bid;
            }

            // 3) SR/Pivot vonalak (price cache)
            var srKeys = ['res_micro', 'sup_micro', 'res_sec', 'sup_sec', 'res_ter', 'sup_ter'];
            for (var i = 0; i < srKeys.length; i++) {
                var key = srKeys[i];
                var val = d[key];
                if (val && val > 0 && pcSr[key] !== val) {
                    if (lineMap[key]) window[lineMap[key]].updatePoints({price: val});
                    pcSr[key] = val;
                }
            }

            // 4) Pozíció vonalak (pos_types: 1=long, -1=short)
            var posTypes = d.pos_types || [0];
            var posPrices = d.pos_prices || [0.0];
            var longs = [], shorts = [];
            for (var i = 0; i < posTypes.length; i++) {
                if (posPrices[i] > 0) {
                    if (posTypes[i] === 1) longs.push(posPrices[i]);
                    else if (posTypes[i] === -1) shorts.push(posPrices[i]);
                }
            }
            syncLines(lineMap.pos_long, longs, pcPos, 'pl');
            syncLines(lineMap.pos_short, shorts, pcPos, 'ps');

            // 5) Pending vonalak (2=limit_long, 3=limit_short, 4=stop_long, 5=stop_short)
            var pendTypes = d.pending_types || [0];
            var pendPrices = d.pending_prices || [0.0];
            var plLong = [], plShort = [], psLong = [], psShort = [];
            for (var i = 0; i < pendTypes.length; i++) {
                if (pendPrices[i] > 0) {
                    if (pendTypes[i] === 2) plLong.push(pendPrices[i]);
                    else if (pendTypes[i] === 3) plShort.push(pendPrices[i]);
                    else if (pendTypes[i] === 4) psLong.push(pendPrices[i]);
                    else if (pendTypes[i] === 5) psShort.push(pendPrices[i]);
                }
            }
            syncLines(lineMap.pend_limit_long, plLong, pcPend, 'pll');
            syncLines(lineMap.pend_limit_short, plShort, pcPend, 'pls');
            syncLines(lineMap.pend_stop_long, psLong, pcPend, 'psl');
            syncLines(lineMap.pend_stop_short, psShort, pcPend, 'pss');

        } catch (e) {
            console.log('[WS-Chart] onmessage error: ' + e.message);
        }
    }

    // === connect: WebSocket nyitás + auto-reconnect ===
    function connect() {
        try {
            var ws = new WebSocket(wsUrl);
            ws.onopen = function() {
                console.log('[WS-Chart] Connected: ' + wsUrl);
            };
            ws.onclose = function() {
                console.log('[WS-Chart] Disconnected, reconnect 2s...');
                setTimeout(connect, 2000);
            };
            ws.onerror = function() {
                console.log('[WS-Chart] WebSocket error');
            };
            ws.onmessage = handleMessage;
        } catch (e) {
            console.log('[WS-Chart] connect error: ' + e.message);
            setTimeout(connect, 2000);
        }
    }

    connect();
})();
