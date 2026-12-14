import { useEffect, useState } from "react";
import { api } from "../api";

const LABELS: Record<string, string> = {
  primary_model_down: "Primary model down",
  all_models_down: "All models down",
  embedding_down: "Embedding down",
  sql_error: "SQL errors",
};

/** Demo-only fault injection switches (component 8). Hidden if the backend has none. */
export default function FaultPanel() {
  const [faults, setFaults] = useState<Record<string, boolean> | null>(null);
  const [open, setOpen] = useState(false);
  useEffect(() => { api.faults().then(setFaults).catch(() => setFaults(null)); }, [open]);
  if (!faults) return null;
  const on = Object.values(faults).some(Boolean);
  return (
    <div className="ml-auto relative">
      <button className={`px-2 py-0.5 rounded border ${on ? "bg-red-600 text-white border-red-600" : "bg-white"}`} onClick={() => setOpen((x) => !x)}>
        Fault injection{on ? " · ON" : ""}
      </button>
      {open && (
        <div className="absolute right-0 mt-1 w-56 bg-white border rounded shadow p-2 z-10 space-y-1">
          {Object.keys(LABELS).map((k) => (
            <label key={k} className="flex items-center gap-2">
              <input type="checkbox" checked={!!faults[k]} onChange={async (e) => setFaults(await api.setFaults({ ...faults, [k]: e.target.checked }))} />
              {LABELS[k]}
            </label>
          ))}
        </div>
      )}
    </div>
  );
}
