from pathlib import Path
import numpy as np
import pandas as pd

RANDOM_SEED = 42  # 固定 seed，任何隨機步驟都要用它，確保可重現
np.random.seed(RANDOM_SEED)

BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / "credit-dirty.csv"
OUTPUT_FILE = BASE_DIR / "credit-clean.csv"
ISOLATED_MISSING_ID_FILE = BASE_DIR / "credit-missing-id.csv"

df = pd.read_csv(INPUT_FILE)
print(f"[INFO] 讀取原始資料：{len(df)} 列、{len(df.columns)} 欄")


def audit_columns(data: pd.DataFrame) -> None:
  """逐欄檢查缺值、型別、格式、範圍、唯一性與類別一致性，供對照 decision_log.md。"""
  print("\n=== 逐欄檢查摘要（defect_triage）===")
  for col in data.columns:
    s = data[col]
    n_null = int(s.isna().sum())
    n_unique = int(s.nunique(dropna=True))
    sample_vals = s.dropna().unique()[:6].tolist()
    print(
        f"- {col}: dtype={s.dtype}, null={n_null}, unique={n_unique},"
        f" samples={sample_vals}"
    )
  dup_exact = int(data.duplicated().sum())
  dup_id = int(data["ID"].dropna().duplicated().sum()) if "ID" in data.columns else 0
  print(f"- 整列完全重複筆數（extra）: {dup_exact} | ID 重複筆數（extra）: {dup_id}\n")


def to_iso_utc_str(val):
  """
    解析三種來源時間並統一轉為 ISO-8601 UTC 字串（YYYY-MM-DDTHH:MM:SSZ）：
    - 網路申請：ISO-8601 UTC（如 2024-01-02T10:00:00Z）
    - 分行臨櫃：含時區偏移（如 2024/01/02 18:00+08:00），無時區者視為台北時間（+08:00）
    - 舊系統：只有日期的 MM/DD/YYYY，視為台北時間（+08:00）後轉 UTC
    - 'not-a-date' 或空白：舊系統損毀無法復原，轉為 pd.NA
    """
  if pd.isna(val):
    return pd.NA
  s = str(val).strip()
  if s == "" or s.lower() in ("nan", "not-a-date"):
    return pd.NA

  if s.endswith("Z"):
    dt = pd.to_datetime(s, utc=True, errors="coerce")
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ") if pd.notna(dt) else pd.NA

  dt_tz = pd.to_datetime(s, errors="coerce")
  if pd.notna(dt_tz):
    if dt_tz.tzinfo is None:
      dt_tz = dt_tz.tz_localize("Asia/Taipei")
    dt_utc = dt_tz.tz_convert("UTC")
    return dt_utc.strftime("%Y-%m-%dT%H:%M:%SZ")

  dt_date = pd.to_datetime(s, format="%m/%d/%Y", errors="coerce")
  if pd.notna(dt_date):
    dt_utc = dt_date.tz_localize("Asia/Taipei").tz_convert("UTC")
    return dt_utc.strftime("%Y-%m-%dT%H:%M:%SZ")

  return pd.NA


# 1. 逐欄檢查
audit_columns(df)

# 2. 依 decision_log.md 規則逐欄／逐列處理

# 2-1. 移除整列完全相同的重複匯出列（同一批資料匯出兩次，申請本身真實）
before_dedup = len(df)
df = df.drop_duplicates().copy()
removed_dup = before_dedup - len(df)
print(f"[DROP] 移除整列完全重複的匯出列：{removed_dup} 列（原因：同一批資料匯出兩次，保留 1 筆）")

# 2-2. 隔離 ID 空白列（匯出遺失、不可自行補值，無法與還款紀錄對帳）
missing_id_mask = df["ID"].isna()
missing_id_df = df[missing_id_mask].copy()
removed_no_id = len(missing_id_df)
if removed_no_id > 0:
  missing_id_df.to_csv(ISOLATED_MISSING_ID_FILE, index=False)
  df = df[~missing_id_mask].copy()
  print(
      f"[ISOLATE] 隔離 ID 空白列：{removed_no_id} 列至"
      f" {ISOLATED_MISSING_ID_FILE}（原因：申請案編號匯出遺失且不可自行補值，無法對帳）"
  )

df["ID"] = df["ID"].astype("int64")

# 2-3. AGE：'unknown'（字跡無法辨識）、'-1'（舊系統未填預設值）、空白（漏填）皆非有效年齡 -> 設為缺值
age_str = df["AGE"].astype(str).str.strip()
age_num = pd.to_numeric(
    age_str.replace({"": np.nan, "nan": np.nan, "unknown": np.nan, "-1": np.nan}),
    errors="coerce",
)
out_of_range_age = age_num.notna() & ((age_num < 0) | (age_num > 120))
if out_of_range_age.any():
  print(f"[WARN] AGE 超出合理範圍（0~120）轉為缺值：{int(out_of_range_age.sum())} 列")
  age_num = age_num.mask(out_of_range_age, np.nan)
df["AGE"] = age_num.astype("Int64")

# 2-4. MARITAL_STATUS：'??' 與空白皆表示拒答 -> 統一轉為缺值
marital_str = df["MARITAL_STATUS"].astype(str).str.strip()
df["MARITAL_STATUS"] = marital_str.replace({"": np.nan, "nan": np.nan, "??": np.nan})

# 2-5. PAY_0：'late' 表示已逾期（至少 1 個月）但未知月數 -> 轉為數值 1，全欄轉為 int64
pay_str = df["PAY_0"].astype(str).str.strip().str.lower()
late_count = int((pay_str == "late").sum())
pay_mapped = pay_str.replace({"late": "1"})
df["PAY_0"] = pd.to_numeric(pay_mapped, errors="raise").astype("int64")
print(f"[FIX] PAY_0 轉換為數值型別（int64），其中 'late' 轉為 1 共 {late_count} 列")

# 2-6. BILL_AMT1：空白代表新戶當月尚未出帳（真實無帳單），維持數值與缺值狀態
df["BILL_AMT1"] = pd.to_numeric(df["BILL_AMT1"], errors="coerce")

# 2-7. default：核卡後 12 個月內是否違約（0/1），維持整數不更動
df["default"] = df["default"].astype("int64")

# 2-8. signup_at：統一轉換為 ISO-8601 UTC 字串（YYYY-MM-DDTHH:MM:SSZ），'not-a-date' 轉為缺值
before_utc_na = int(df["signup_at"].isna().sum())
df["signup_at"] = df["signup_at"].apply(to_iso_utc_str)
after_utc_na = int(df["signup_at"].isna().sum())
print(
    "[FIX] signup_at 統一轉為 ISO-8601 UTC 格式（YYYY-MM-DDTHH:MM:SSZ），"
    f"無法解析／損毀空值共 {after_utc_na - before_utc_na} 列"
)

# 2-9. LEAK_FUTURE_DEFAULT：保留欄位不整欄刪除，維持 0/1 整數型別；建模特徵選取時需排除此欄避免資料洩漏
df["LEAK_FUTURE_DEFAULT"] = df["LEAK_FUTURE_DEFAULT"].astype("int64")
print(
    "[NOTE] 保留 LEAK_FUTURE_DEFAULT 欄位於輸出檔以符合「不整欄刪除」規範，"
    "但提醒建模時不得作為特徵使用（申請當下無法取得）。"
)

# 3. 輸出清理後檔案
df.to_csv(OUTPUT_FILE, index=False)
print(f"\n[DONE] 已輸出 {OUTPUT_FILE}（共 {len(df)} 列、{len(df.columns)} 欄）")
print(df.dtypes)