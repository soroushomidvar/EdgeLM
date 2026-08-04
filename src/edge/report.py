"""Excel report writer (Summary + per-mode Details + Config sheet)."""
import json


def _flatten(d, prefix=''):
    items = []
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict):
            items += _flatten(v, key)
        else:
            items.append((key, json.dumps(v) if isinstance(v, list) else str(v)))
    return items



def write_excel(path, summary_rows, details, config):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    blue = PatternFill('solid', fgColor='1F4E78')
    hdr = Font(bold=True, color='FFFFFF')
    pos = Font(color='006100', bold=True)
    neg = Font(color='9C0006', bold=True)
    ctr = Alignment(horizontal='center')

    wb = Workbook()
    ws = wb.active
    ws.title = 'Summary'
    ds_cols = sorted({d for r in summary_rows for d in r['per_dataset']})
    head = ['task', 'mode', 'metric', 'score', 'Δ vs zero', 'n_test', 'K',
            'seed', 'provider', 'model'] + ds_cols
    for c, h in enumerate(head, 1):
        cell = ws.cell(1, c, h)
        cell.fill, cell.font, cell.alignment = blue, hdr, ctr
    zero = next((r['score'] for r in summary_rows if r['mode'] == 'zero'), None)
    for ri, r in enumerate(summary_rows, 2):
        delta = (r['score'] - zero) if (zero is not None and r['mode'] != 'zero') else None
        row = [r['task'], r['mode'], r['metric'], round(r['score'], 4),
               (round(delta, 4) if delta is not None else None),
               r['n_test'], r['K'], r['seed'], r['provider'], r['model']]
        row += [round(r['per_dataset'].get(d, float('nan')), 4)
                if d in r['per_dataset'] else None for d in ds_cols]
        for c, v in enumerate(row, 1):
            cell = ws.cell(ri, c, v)
            cell.alignment = ctr
            if c == 5 and isinstance(v, float):
                cell.font = pos if v > 0 else (neg if v < 0 else Font(color='808080'))
    for c in range(1, len(head) + 1):
        ws.column_dimensions[get_column_letter(c)].width = 13
    ws.freeze_panes = 'A2'

    for mode, rows in details.items():
        wd = wb.create_sheet(f'Details {mode}'[:31])
        dh = ['dataset', 'gold', 'prediction', 'score']
        for c, h in enumerate(dh, 1):
            cell = wd.cell(1, c, h)
            cell.fill, cell.font, cell.alignment = blue, hdr, ctr
        for ri, r in enumerate(rows, 2):
            wd.cell(ri, 1, r['dataset'])
            wd.cell(ri, 2, r['gold'])
            wd.cell(ri, 3, r['prediction'])
            sc = wd.cell(ri, 4, r['score'])
            sc.font = pos if r['score'] >= 1 else (neg if r['score'] == 0 else Font())
        for c, w in enumerate([14, 40, 40, 8], 1):
            wd.column_dimensions[get_column_letter(c)].width = w
        wd.freeze_panes = 'A2'

    wc = wb.create_sheet('Config')
    for c, h in enumerate(['Parameter', 'Value'], 1):
        cell = wc.cell(1, c, h)
        cell.fill, cell.font = blue, hdr
    for ri, (k, v) in enumerate(_flatten(config), 2):
        wc.cell(ri, 1, k)
        wc.cell(ri, 2, v)
    wc.column_dimensions['A'].width = 34
    wc.column_dimensions['B'].width = 60
    wc.freeze_panes = 'A2'
    wb.save(path)

