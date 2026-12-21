import os

code = """//+------------------------------------------------------------------+
//|                                      Tick_Exporter_v4.mq5        |
//|  Multi-year tick downloader — chunked, resumable, MQL5/Files     |
//|  Automatikus instrumentum-erzekeles, Ev.Honap.Nap idotartam      |
//+------------------------------------------------------------------+
#property copyright "Copyright 2026, Z.ai Copilot"
#property version   "4.1"
#property description "Tick letolto script. Automata szimbolum, Ev.Honap.Nap intervallum, MQL5/Files mentes."
#property script_show_inputs

input group "=== Instrumentum ==="
input string   InpCustomSymbol = "";             // Szimbolum (uresen hagyva = aktualis chart szimboluma)

input group "=== Idotartam (Ev.Honap.Nap) ==="
input datetime InpStartDate    = D'2026.01.01 00:00:00'; // Kezdo datum (Ev.Honap.Nap)
input datetime InpEndDate      = D'2026.11.17 23:59:59'; // Zaro datum (Ev.Honap.Nap)
input bool     InpSplitMonthly = false;                   // Havi bontasu fajlok? (false = 1 db osszefuggo CSV fajl)

input group "=== Kimenet & Memoria ==="
input string   InpSubdir       = "";             // Alkönyvtar az MQL5/Files/ alatt (ures = kozvetlenul a Files mappaba)
input bool     InpOverwrite    = true;           // Meglevo fajl felulirasa?
input int      InpChunkSize    = 500000;         // Chunk meret (tick/block) — memoriavedelem

// Segedfuggveny: Szam formazasa (K, M)
string FormatNumber(long n)
{
   if(n >= 1000000) return StringFormat("%.2fM", n/1000000.0);
   if(n >= 1000)    return StringFormat("%.1fK", n/1000.0);
   return IntegerToString(n);
}

// Egy adott idointervallum tickjeinek kiirasa fajlba
long ExportTickRange(string symbol, int digits, ulong start_msc, ulong end_msc, string fname)
{
   if(!InpOverwrite && FileIsExist(fname))
   {
      PrintFormat("  SKIP (letezik): %s", fname);
      return 0;
   }

   int file_handle = FileOpen(fname, FILE_WRITE|FILE_CSV|FILE_ANSI, ',');
   if(file_handle == INVALID_HANDLE)
   {
      PrintFormat("Hiba a fajl megnyitasakor: %s (Kod: %d)", fname, GetLastError());
      return -1;
   }

   // Fejlec kiirasa
   FileWriteString(file_handle, "Time,Bid,Ask,Volume,Flags\\r\\n");

   ulong cursor = start_msc;
   long range_ticks = 0;

   while(cursor < end_msc)
   {
      MqlTick ticks[];
      int copied = CopyTicksRange(symbol, ticks, COPY_TICKS_ALL, cursor, end_msc);

      if(copied <= 0)
      {
         if(copied < 0)
            PrintFormat("CopyTicksRange hiba: %d ennel: %s", GetLastError(), TimeToString((datetime)(cursor/1000)));
         break;
      }

      int limit = (copied > InpChunkSize) ? InpChunkSize : copied;

      for(int i = 0; i < limit; i++)
      {
         string t = TimeToString(ticks[i].time, TIME_DATE|TIME_SECONDS);
         string row = StringFormat("%s.%03d,%s,%s,%d,%d\\r\\n",
                                   t,
                                   (int)(ticks[i].time_msc % 1000),
                                   DoubleToString(ticks[i].bid, digits),
                                   DoubleToString(ticks[i].ask, digits),
                                   (int)ticks[i].volume,
                                   (int)ticks[i].flags);
         FileWriteString(file_handle, row);
      }

      range_ticks += limit;

      if(limit > 0)
         cursor = ticks[limit - 1].time_msc + 1;
      else
         break;

      if(range_ticks % 1000000 == 0)
         PrintFormat("    ...%s tick kiirva ide: %s", FormatNumber(range_ticks), fname);
   }

   FileClose(file_handle);

   if(range_ticks > 0)
   {
      PrintFormat("  Mentve: %s (%s tick)", fname, FormatNumber(range_ticks));
   }
   else
   {
      FileDelete(fname);
      PrintFormat("  %s: Nincs tick adat a megadott intervallumban (torolve).", fname);
   }

   return range_ticks;
}

//+------------------------------------------------------------------+
//| Script OnStart                                                   |
//+------------------------------------------------------------------+
void OnStart()
{
   // 1. Instrumentum erzekelese
   string symbol = (InpCustomSymbol != "") ? InpCustomSymbol : _Symbol;
   StringToUpper(symbol);
   StringTrimLeft(symbol);
   StringTrimRight(symbol);

   if(!SymbolSelect(symbol, true))
   {
      PrintFormat("Hiba: A megadott szimbolum (%s) nem talalhato a Market Watch-ban!", symbol);
      Alert(StringFormat("Hiba: Szimbolum nem elerheto: %s", symbol));
      return;
   }

   int digits = (int)SymbolInfoInteger(symbol, SYMBOL_DIGITS);
   if(digits <= 0) digits = _Digits;

   // 2. Datumok ellenorzese
   datetime start_dt = InpStartDate;
   datetime end_dt   = InpEndDate;

   if(start_dt >= end_dt)
   {
      PrintFormat("Hibas idotartam: Kezdo datum (%s) >= Zaro datum (%s)!",
                  TimeToString(start_dt, TIME_DATE), TimeToString(end_dt, TIME_DATE));
      Alert("Hibas idotartam: A kezdo datum nem lehet nagyobb vagy egyenlo a zaro datumnal!");
      return;
   }

   PrintFormat("===========================================================");
   PrintFormat("Tick Exporter v4.1 Inditasa");
   PrintFormat("Instrumentum:       %s (Tizedesjegyek: %d)", symbol, digits);
   PrintFormat("Idotartam:          %s -> %s",
               TimeToString(start_dt, TIME_DATE|TIME_SECONDS),
               TimeToString(end_dt, TIME_DATE|TIME_SECONDS));
   PrintFormat("Celkonyvtar:        MQL5\\\\Files%s", (InpSubdir != "") ? ("\\\\" + InpSubdir) : "");
   PrintFormat("===========================================================");

   long total_ticks = 0;
   int total_files = 0;

   // 3. Exportalas vegrehajtasa
   if(!InpSplitMonthly)
   {
      // Egyetlen osszefuggo CSV fajl a teljes idoszakra
      MqlDateTime s_ts, e_ts;
      TimeToStruct(start_dt, s_ts);
      TimeToStruct(end_dt, e_ts);

      string file_part = StringFormat("%s_Ticks_%04d%02d%02d_%04d%02d%02d.csv",
                                      symbol,
                                      s_ts.year, s_ts.mon, s_ts.day,
                                      e_ts.year, e_ts.mon, e_ts.day);

      string fname = (InpSubdir != "") ? (InpSubdir + "/" + file_part) : file_part;

      ulong start_msc = (ulong)start_dt * 1000;
      ulong end_msc   = (ulong)end_dt * 1000;

      long ticks = ExportTickRange(symbol, digits, start_msc, end_msc, fname);
      if(ticks > 0)
      {
         total_ticks += ticks;
         total_files++;
      }
   }
   else
   {
      // Havi bontasu fajlok
      MqlDateTime cur_ts, end_ts;
      TimeToStruct(start_dt, cur_ts);
      TimeToStruct(end_dt, end_ts);

      int y = cur_ts.year;
      int m = cur_ts.mon;

      while(y < end_ts.year || (y == end_ts.year && m <= end_ts.mon))
      {
         // Honap kezdete
         MqlDateTime m_start_ts;
         m_start_ts.year = y;
         m_start_ts.mon  = m;
         m_start_ts.day  = (y == cur_ts.year && m == cur_ts.mon) ? cur_ts.day : 1;
         m_start_ts.hour = (y == cur_ts.year && m == cur_ts.mon) ? cur_ts.hour : 0;
         m_start_ts.min  = (y == cur_ts.year && m == cur_ts.mon) ? cur_ts.min : 0;
         m_start_ts.sec  = (y == cur_ts.year && m == cur_ts.mon) ? cur_ts.sec : 0;
         datetime cur_month_start = StructToTime(m_start_ts);

         // Honap vege (vagy zaro datum)
         MqlDateTime next_m_ts = m_start_ts;
         next_m_ts.mon++;
         next_m_ts.day  = 1;
         next_m_ts.hour = 0;
         next_m_ts.min  = 0;
         next_m_ts.sec  = 0;
         if(next_m_ts.mon > 12) { next_m_ts.mon = 1; next_m_ts.year++; }
         datetime cur_month_end = StructToTime(next_m_ts);

         if(cur_month_end > end_dt) cur_month_end = end_dt;

         ulong start_msc = (ulong)cur_month_start * 1000;
         ulong end_msc   = (ulong)cur_month_end * 1000;

         string file_part = StringFormat("%s_Ticks_%04d-%02d.csv", symbol, y, m);
         string fname = (InpSubdir != "") ? (InpSubdir + "/" + file_part) : file_part;

         long ticks = ExportTickRange(symbol, digits, start_msc, end_msc, fname);
         if(ticks > 0)
         {
            total_ticks += ticks;
            total_files++;
         }

         m++;
         if(m > 12) { m = 1; y++; }
      }
   }

   PrintFormat("===========================================================");
   PrintFormat("KESZ! Osszesen mentve: %d fajl, %s tick (%d)",
               total_files, FormatNumber(total_ticks), total_ticks);
   PrintFormat("Helye: MQL5\\\\Files%s", (InpSubdir != "") ? ("\\\\" + InpSubdir) : "");
   PrintFormat("===========================================================");

   Alert(StringFormat("Tick export KESZ!\\nSzimbolum: %s\\nFajlok: %d\\nOsszes tick: %s\\nKonyvtar: MQL5/Files",
                      symbol, total_files, FormatNumber(total_ticks)));
}
//+------------------------------------------------------------------+
"""

target_path = "/home/Jules/.wine/drive_c/Program Files/MetaTrader 5 IC Markets EU/MQL5/Scripts/Tick_Exporter_v4.mq5"
with open(target_path, "w", encoding="utf-16-le") as f:
    f.write(code)

print("Saved cleanly to:", target_path)
