bl_info = {
    "name": "ModelCheck",
    "author": "Dmitriy Hi",
    "version": (2, 5, 1),
    "blender": (4, 0, 0),
    "location": "View3D > Sidebar > ModelCheck",
    "description": "Educational QC tool with UV quality check",
    "category": "3D View",
}

import bpy
import bmesh
import re
import math
import collections
import mathutils
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.geometry import intersect_line_line

TRIS_LIMIT        = 3000
UV_STRETCH_LIMIT  = 5.0
UV_OVERLAP_LIMIT  = 0.0
MAX_MATERIAL_SLOTS = 3
MAX_MODEL_SIZE    = 3.0

STANDARD_NAMES = [
    "Cube", "Sphere", "Cylinder", "Plane",
    "Cone", "Torus", "Suzanne", "Circle",
    "Grid", "Monkey"
]

# Метка устаревших данных (объект сменился, но пункт не перечитан)
STALE = "NEEDS_RECHECK"


def status_icon(ok):
    return 'CHECKMARK' if ok else 'ERROR'


def is_standard_blender_name(name):
    for base in STANDARD_NAMES:
        if name == base:
            return True
        if re.fullmatch(rf"{base}\.\d+", name):
            return True
    return False


def is_english_name(name):
    clean = name.replace('.', '').replace('_', '').replace('-', '').replace(' ', '')
    if clean.isdigit():
        return False
    return bool(re.match(r'^[A-Za-z0-9_\-\. ]+$', name))


# ---------------------------------------------------------------------------
# Геометрические утилиты
# ---------------------------------------------------------------------------

def _is_point_in_triangle(p, a, b, c):
    v0, v1, v2 = c - a, b - a, p - a
    d00, d01, d02 = v0.dot(v0), v0.dot(v1), v0.dot(v2)
    d11, d12 = v1.dot(v1), v1.dot(v2)
    denom = d00 * d11 - d01 * d01
    if abs(denom) < 1e-6:
        return False
    inv = 1.0 / denom
    u = (d11 * d02 - d01 * d12) * inv
    v = (d00 * d12 - d01 * d02) * inv
    return (u >= 1e-4) and (v >= 1e-4) and (u + v <= 1.0 - 1e-4)


def _do_lines_intersect(a, b, c, d):
    def ccw(A, B, C):
        return (C.y - A.y) * (B.x - A.x) > (B.y - A.y) * (C.x - A.x)
    if (ccw(a, c, d) != ccw(b, c, d)) and (ccw(a, b, c) != ccw(a, b, d)):
        if ((a - c).length < 1e-4 or (a - d).length < 1e-4 or
                (b - c).length < 1e-4 or (b - d).length < 1e-4):
            return False
        return True
    return False


def _check_triangles_overlap(tri1, tri2):
    edges1 = [(tri1[0], tri1[1]), (tri1[1], tri1[2]), (tri1[2], tri1[0])]
    edges2 = [(tri2[0], tri2[1]), (tri2[1], tri2[2]), (tri2[2], tri2[0])]
    for e1 in edges1:
        for e2 in edges2:
            if _do_lines_intersect(e1[0], e1[1], e2[0], e2[1]):
                return True
    for p in tri1:
        if _is_point_in_triangle(p, tri2[0], tri2[1], tri2[2]):
            return True
    for p in tri2:
        if _is_point_in_triangle(p, tri1[0], tri1[1], tri1[2]):
            return True
    return False


# ---------------------------------------------------------------------------
# Z-fighting (исправленный: корректная фильтрация смежных граней)
# ---------------------------------------------------------------------------

def _check_z_fighting(bm):
    """
    Поиск граней наложенных друг на друга в 3D.
    Исправление: смежными считаются грани с >= 1 общей вершиной —
    это убирает ложные срабатывания на кубе и угловых соединениях.
    Грани группируются по плоскости, внутри группы — grid bucketing.
    """
    triangles3d = []
    for face in bm.faces:
        if len(face.verts) < 3:
            continue
        normal = face.normal.copy()
        center = face.calc_center_median()
        vert_indices = frozenset(v.index for v in face.verts)
        for i in range(1, len(face.verts) - 1):
            tri_verts = (
                face.verts[0].co.copy(),
                face.verts[i].co.copy(),
                face.verts[i + 1].co.copy(),
            )
            triangles3d.append((face.index, tri_verts, normal, center, vert_indices))

    if not triangles3d:
        return 0

    def normal_key(n):
        # Канонизируем нормаль: берём направление с положительным первым ненулевым
        nx, ny, nz = n.x, n.y, n.z
        for val in (nx, ny, nz):
            if abs(val) > 1e-3:
                if val < 0:
                    nx, ny, nz = -nx, -ny, -nz
                break
        return (round(nx, 2), round(ny, 2), round(nz, 2))

    plane_groups = collections.defaultdict(list)
    for tri in triangles3d:
        f_idx, verts, normal, center, v_ids = tri
        nk = normal_key(normal)
        dk = round(center.dot(normal), 2)
        plane_groups[(nk, dk)].append(tri)

    z_fighting_faces = set()
    CELL_SIZE = 0.5

    for group in plane_groups.values():
        if len(group) < 2:
            continue

        n1 = group[0][2]
        ortho_y = n1.orthogonal().normalized()
        ortho_x = n1.cross(ortho_y).normalized()

        projected = []
        for f_idx, verts, normal, center, v_ids in group:
            pts = [mathutils.Vector((v.dot(ortho_x), v.dot(ortho_y))) for v in verts]
            min_x = min(p.x for p in pts)
            max_x = max(p.x for p in pts)
            min_y = min(p.y for p in pts)
            max_y = max(p.y for p in pts)
            projected.append((f_idx, pts, v_ids, min_x, max_x, min_y, max_y))

        grid = collections.defaultdict(list)
        for idx, (f_idx, pts, v_ids, min_x, max_x, min_y, max_y) in enumerate(projected):
            for cx in range(int(min_x / CELL_SIZE), int(max_x / CELL_SIZE) + 1):
                for cy in range(int(min_y / CELL_SIZE), int(max_y / CELL_SIZE) + 1):
                    grid[(cx, cy)].append(idx)

        checked_pairs = set()
        for cell_indices in grid.values():
            if len(cell_indices) < 2:
                continue
            for ii in range(len(cell_indices)):
                i = cell_indices[ii]
                for jj in range(ii + 1, len(cell_indices)):
                    j = cell_indices[jj]
                    pair = (min(i, j), max(i, j))
                    if pair in checked_pairs:
                        continue
                    checked_pairs.add(pair)

                    f_idx1, pts1, v_ids1, *_ = projected[i]
                    f_idx2, pts2, v_ids2, *_ = projected[j]

                    if f_idx1 == f_idx2:
                        continue
                    # ИСПРАВЛЕНИЕ: пропускаем любые грани с >= 1 общей вершиной
                    if v_ids1.intersection(v_ids2):
                        continue
                    if _check_triangles_overlap(pts1, pts2):
                        z_fighting_faces.add(f_idx1)
                        z_fighting_faces.add(f_idx2)

    return len(z_fighting_faces)


# ---------------------------------------------------------------------------
# Перекруты граней (twisted / non-planar faces)
# ---------------------------------------------------------------------------

def _check_twisted_faces(bm):
    """
    Ищет грани у которых вершины не лежат в одной плоскости.
    Применимо только к квадам и n-гонам (треугольник всегда плоский).
    Метод: сравниваем нормаль первого подтреугольника с нормалями остальных.
    Если угол отклонения > порога — грань перекручена.
    """
    TWIST_THRESHOLD_DEG = 5.0  # допустимое отклонение в градусах
    cos_threshold = math.cos(math.radians(TWIST_THRESHOLD_DEG))

    twisted_count = 0
    for face in bm.faces:
        verts = face.verts
        if len(verts) < 4:
            continue  # треугольник всегда плоский

        coords = [v.co for v in verts]
        # Нормаль первого подтреугольника (0, 1, 2)
        e1 = coords[1] - coords[0]
        e2 = coords[2] - coords[0]
        ref_normal = e1.cross(e2)
        if ref_normal.length < 1e-8:
            continue
        ref_normal.normalize()

        is_twisted = False
        for i in range(1, len(coords) - 1):
            ea = coords[i] - coords[0]
            eb = coords[i + 1] - coords[0]
            n = ea.cross(eb)
            if n.length < 1e-8:
                continue
            n.normalize()
            if abs(n.dot(ref_normal)) < cos_threshold:
                is_twisted = True
                break

        if is_twisted:
            twisted_count += 1

    return twisted_count


# ---------------------------------------------------------------------------
# UV Quality
# ---------------------------------------------------------------------------

def check_uv_quality(obj):
    if obj.type != 'MESH':
        return -1.0, -1.0, "Ошибка: Выберите Mesh"
    me = obj.data
    if not me.uv_layers:
        return -1.0, -1.0, "Нет UV-карты"

    uv_layer_name = me.uv_layers.active.name
    bpy.ops.object.mode_set(mode='EDIT')
    bm = bmesh.from_edit_mesh(me)
    uv_layer = bm.loops.layers.uv[uv_layer_name]
    bm.faces.ensure_lookup_table()

    # 1. Искажения
    total_3d_area = 0.0
    total_uv_area = 0.0
    for face in bm.faces:
        total_3d_area += face.calc_area()
        if len(face.loops) >= 3:
            uv_coords = [lp[uv_layer].uv for lp in face.loops]
            uv0 = uv_coords[0]
            for i in range(1, len(uv_coords) - 1):
                uv1, uv2 = uv_coords[i], uv_coords[i + 1]
                total_uv_area += 0.5 * abs(
                    uv0.x * (uv1.y - uv2.y) + uv1.x * (uv2.y - uv0.y) + uv2.x * (uv0.y - uv1.y))

    if total_3d_area == 0 or total_uv_area == 0:
        bpy.ops.object.mode_set(mode='OBJECT')
        return -1.0, -1.0, "Ошибка: Нулевая площадь"

    scale_factor = total_uv_area / total_3d_area
    stretch_deviation = 0.0
    for face in bm.faces:
        area_3d = face.calc_area() * scale_factor
        uv_face_area = 0.0
        if len(face.loops) >= 3:
            uv_coords = [lp[uv_layer].uv for lp in face.loops]
            uv0 = uv_coords[0]
            for i in range(1, len(uv_coords) - 1):
                uv1, uv2 = uv_coords[i], uv_coords[i + 1]
                uv_face_area += 0.5 * abs(
                    uv0.x * (uv1.y - uv2.y) + uv1.x * (uv2.y - uv0.y) + uv2.x * (uv0.y - uv1.y))
        if area_3d > 0:
            stretch_deviation += abs(uv_face_area - area_3d) / area_3d
    avg_stretch_percent = min((stretch_deviation / len(bm.faces)) * 100, 100.0)

    # 2. Пересечения — grid bucketing
    UV_CELL = 0.05
    uv_triangles = []
    for face in bm.faces:
        if len(face.loops) >= 3:
            loops = face.loops
            vert_ids = [v.index for v in face.verts]
            uv0_co = loops[0][uv_layer].uv
            for i in range(1, len(loops) - 1):
                tri_uv = (uv0_co, loops[i][uv_layer].uv, loops[i + 1][uv_layer].uv)
                tri_verts = (vert_ids[0], vert_ids[i], vert_ids[i + 1])
                uv_triangles.append((face.index, tri_uv, tri_verts))

    overlapping_face_indices = set()
    if uv_triangles:
        uv_extended = []
        for f_idx, tri_uv, tri_verts in uv_triangles:
            min_u = min(p.x for p in tri_uv); max_u = max(p.x for p in tri_uv)
            min_v = min(p.y for p in tri_uv); max_v = max(p.y for p in tri_uv)
            uv_extended.append((f_idx, tri_uv, tri_verts, min_u, max_u, min_v, max_v))

        uv_grid = collections.defaultdict(list)
        for idx, (f_idx, tri_uv, tri_verts, min_u, max_u, min_v, max_v) in enumerate(uv_extended):
            for cu in range(int(min_u / UV_CELL), int(max_u / UV_CELL) + 1):
                for cv in range(int(min_v / UV_CELL), int(max_v / UV_CELL) + 1):
                    uv_grid[(cu, cv)].append(idx)

        checked_pairs = set()
        for cell_indices in uv_grid.values():
            if len(cell_indices) < 2:
                continue
            for ii in range(len(cell_indices)):
                i = cell_indices[ii]
                f_idx1, tri1, v_ids1, *_ = uv_extended[i]
                for jj in range(ii + 1, len(cell_indices)):
                    j = cell_indices[jj]
                    pair = (min(i, j), max(i, j))
                    if pair in checked_pairs:
                        continue
                    checked_pairs.add(pair)
                    f_idx2, tri2, v_ids2, *_ = uv_extended[j]
                    if f_idx1 == f_idx2:
                        continue
                    if set(v_ids1).intersection(set(v_ids2)):
                        continue
                    if _check_triangles_overlap(tri1, tri2):
                        overlapping_face_indices.add(f_idx1)
                        overlapping_face_indices.add(f_idx2)

    overlap_percent = (len(overlapping_face_indices) / max(len(bm.faces), 1)) * 100
    bpy.ops.object.mode_set(mode='OBJECT')
    return avg_stretch_percent, overlap_percent, "ОК"


# ---------------------------------------------------------------------------
# Вспомогательные функции пересчёта отдельных блоков
# Каждая возвращает dict с ключами, которые пишутся прямо в results
# ---------------------------------------------------------------------------

def _compute_name(obj):
    name_ok = is_english_name(obj.name) and not is_standard_blender_name(obj.name)
    return {
        "name": f"EN | {obj.name}" if name_ok else "Error - проверьте имя модели",
        "name_ok": name_ok,
    }

def _compute_modifiers(obj):
    cnt = len(obj.modifiers)
    return {"modifier_count": cnt, "modifiers_ok": cnt == 0}

def _compute_uv(obj):
    stretch_val, overlap_val, uv_status = check_uv_quality(obj)
    has_uv = uv_status == "ОК"
    stretch_ok = (stretch_val <= UV_STRETCH_LIMIT) if has_uv else False
    overlap_ok = (overlap_val <= UV_OVERLAP_LIMIT) if has_uv else False
    return {
        "has_uv": has_uv, "uv_status": uv_status,
        "uv_stretch": stretch_val, "uv_overlap": overlap_val,
        "uv_stretch_ok": stretch_ok, "uv_overlap_ok": overlap_ok,
    }

def _compute_tris(obj, bm):
    bm_t = bm.copy()
    bmesh.ops.triangulate(bm_t, faces=bm_t.faces)
    cnt = len(bm_t.faces)
    bm_t.free()
    return {"tris_count": cnt, "tris_ok": cnt <= TRIS_LIMIT}

def _compute_ngons(bm):
    cnt = sum(1 for f in bm.faces if len(f.verts) > 4)
    return {"ngon_count": cnt, "ngon_ok": cnt == 0}

def _compute_geometry(obj, bm):
    # Неманифолдная геометрия
    bm.edges.ensure_lookup_table()
    non_manifold = sum(1 for edge in bm.edges if not edge.is_manifold)

    # Самопересечения
    depsgraph = bpy.context.evaluated_depsgraph_get()
    obj_eval = obj.evaluated_get(depsgraph)
    mesh_eval = obj_eval.to_mesh()

    bm_eval = bmesh.new()
    bm_eval.from_mesh(mesh_eval)
    bm_eval.transform(obj.matrix_world)
    bm_eval.faces.ensure_lookup_table()
    bm_eval.edges.ensure_lookup_table()

    self_intersecting_faces = set()

    bmesh.ops.triangulate(bm_eval, faces=bm_eval.faces)
    bm_eval.faces.ensure_lookup_table()
    bm_eval.edges.ensure_lookup_table()

    bvh = BVHTree.FromBMesh(bm_eval, epsilon=0.0001)
    intersections = bvh.overlap(bvh)

    for f_idx1, f_idx2 in intersections:
        if f_idx1 == f_idx2:
            continue

        face1 = bm_eval.faces[f_idx1]
        face2 = bm_eval.faces[f_idx2]

        common_verts = set(v.index for v in face1.verts).intersection(set(v.index for v in face2.verts))
        if len(common_verts) >= 2:
            continue

        self_intersecting_faces.add(f_idx1)
        self_intersecting_faces.add(f_idx2)

    edges = bm_eval.edges
    for i in range(len(edges)):
        e1 = edges[i]
        p1, p2 = e1.verts[0].co, e1.verts[1].co

        for j in range(i + 1, len(edges)):
            e2 = edges[j]
            if set(e1.verts).intersection(set(e2.verts)):
                continue

            p3, p4 = e2.verts[0].co, e2.verts[1].co

            res = intersect_line_line(p1, p2, p3, p4)
            if res:
                c1, c2 = res
                if (c1 - c2).length < 0.001:
                    if (c1 - p1).dot(c1 - p2) <= 0 and (c2 - p3).dot(c2 - p4) <= 0:
                        for f in e1.link_faces: self_intersecting_faces.add(f.index)
                        for f in e2.link_faces: self_intersecting_faces.add(f.index)

    self_intersection_count = len(self_intersecting_faces)

    bm_eval.free()
    obj_eval.to_mesh_clear()

    return {
        "non_manifold_count": non_manifold, "non_manifold_ok": non_manifold == 0,
        "self_intersection_count": self_intersection_count, "self_intersection_ok": self_intersection_count == 0,
    }

def _compute_orphans(bm):
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    ov = sum(1 for v in bm.verts if len(v.link_edges) == 0)
    oe = sum(1 for e in bm.edges if len(e.link_faces) == 0)
    return {
        "orphan_verts_count": ov, "orphan_verts_ok": ov == 0,
        "orphan_edges_count": oe, "orphan_edges_ok": oe == 0,
    }

def _compute_origin(obj):
    bbox = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    mn = Vector((min(v.x for v in bbox), min(v.y for v in bbox), min(v.z for v in bbox)))
    mx = Vector((max(v.x for v in bbox), max(v.y for v in bbox), max(v.z for v in bbox)))
    org = obj.matrix_world.translation
    ok = mn.x <= org.x <= mx.x and mn.y <= org.y <= mx.y and mn.z <= org.z <= mx.z
    return {"origin_ok": ok}

def _compute_materials(obj):
    mesh = obj.data
    slots_count = len(obj.material_slots)
    has_materials = slots_count > 0
    slots_ok = slots_count <= MAX_MATERIAL_SLOTS if has_materials else True
    empty_slots = unused_materials = bad_material_names = 0
    used_indices = {poly.material_index for poly in mesh.polygons}
    material_names = []
    for i, slot in enumerate(obj.material_slots):
        mat = slot.material
        if not mat:
            empty_slots += 1
            continue
        material_names.append(mat.name)
        if i not in used_indices:
            unused_materials += 1
        if mat.name.startswith("Material") or is_standard_blender_name(mat.name) or not is_english_name(mat.name):
            bad_material_names += 1
    dup = len(material_names) - len(set(material_names))
    return {
        "slots_count": slots_count, "slots_ok": slots_ok, "has_materials": has_materials,
        "empty_slots": empty_slots, "empty_ok": empty_slots == 0 if has_materials else True,
        "unused_materials": unused_materials, "unused_ok": unused_materials == 0 if has_materials else True,
        "bad_material_names": bad_material_names, "material_names_ok": bad_material_names == 0 if has_materials else True,
        "duplicate_materials": dup, "duplicate_ok": dup == 0 if has_materials else True,
    }

def _compute_size(obj, bm):
    dims = obj.dimensions
    size_ok = dims.x <= MAX_MODEL_SIZE and dims.y <= MAX_MODEL_SIZE and dims.z <= MAX_MODEL_SIZE
    sx, sy, sz = obj.scale
    scale_ok = abs(sx - sy) < 0.0001 and abs(sx - sz) < 0.0001
    # element count
    visited = set()
    element_count = 0
    bm.faces.ensure_lookup_table()
    for face in bm.faces:
        if face.index in visited:
            continue
        stack = [face]; element_count += 1
        while stack:
            cur = stack.pop()
            if cur.index in visited:
                continue
            visited.add(cur.index)
            for edge in cur.edges:
                for lf in edge.link_faces:
                    if lf.index not in visited:
                        stack.append(lf)
    return {
        "dims": dims, "size_ok": size_ok,
        "scale": obj.scale, "scale_ok": scale_ok,
        "element_count": element_count,
    }


# ---------------------------------------------------------------------------
# Подсчёт итогового балла из результатов
# ---------------------------------------------------------------------------

# Карта: ключ_bool -> сколько единиц в score_total занимает пункт
SCORE_MAP = [
    ("name_ok",           1),
    ("modifiers_ok",      1),
    ("uv_stretch_ok",     1),
    ("uv_overlap_ok",     1),
    ("tris_ok",           1),
    ("ngon_ok",           1),
    ("non_manifold_ok",  1),
    ("self_intersection_ok", 1),
    ("orphan_verts_ok",   1),
    ("orphan_edges_ok",   1),
    ("origin_ok",         1),
    ("slots_ok",          1),
    ("empty_ok",          1),
    ("unused_ok",         1),
    ("material_names_ok", 1),
    ("duplicate_ok",      1),
    ("size_ok",           1),
    ("scale_ok",          1),
]

def _recalc_score(results):
    score_ok = 0
    score_total = 0
    for key, units in SCORE_MAP:
        val = results.get(key)
        if val is None or val == STALE:
            continue
        score_total += units
        if val:
            score_ok += units
    final = int(round(score_ok / score_total * 100)) if score_total > 0 else 0
    if score_ok == score_total:
        final = 100
    results["final_score"] = final
    results["score_ok"] = score_ok
    results["score_total"] = score_total
    return results


# ---------------------------------------------------------------------------
# Оператор: полная проверка
# ---------------------------------------------------------------------------

class MODEL_OT_check(bpy.types.Operator):
    bl_idname = "modelcheck.run"
    bl_label = "Проверить модель"

    def execute(self, context):
        obj = context.active_object
        if context.mode == 'EDIT_MESH':
            bpy.ops.object.mode_set(mode='OBJECT')
        if not obj or obj.type != 'MESH':
            self.report({'ERROR'}, 'Выберите Mesh объект')
            return {'CANCELLED'}

        mesh = obj.data
        bm = bmesh.new()
        bm.from_mesh(mesh)

        results = {"checked_obj_name": obj.name}
        results.update(_compute_name(obj))
        results.update(_compute_modifiers(obj))

        # UV (переключает режим, поэтому пересоздаём bm после)
        results.update(_compute_uv(obj))
        bm.free()
        bm = bmesh.new()
        bm.from_mesh(mesh)

        results.update(_compute_tris(obj, bm))
        results.update(_compute_ngons(bm))
        results.update(_compute_geometry(obj, bm))
        results.update(_compute_orphans(bm))
        results.update(_compute_origin(obj))
        results.update(_compute_materials(obj))
        results.update(_compute_size(obj, bm))

        bm.free()
        _recalc_score(results)
        context.scene.modelcheck_results = str(results)
        self.report({'INFO'}, f'✅ Проверка завершена! Балл: {results["final_score"]}/100')
        return {'FINISHED'}


# ---------------------------------------------------------------------------
# Оператор: обновление одного блока
# ---------------------------------------------------------------------------

def _get_results(context):
    data = context.scene.modelcheck_results
    if not data:
        return None
    try:
        return eval(data)
    except Exception:
        return None


def _invalidate_all(results):
    """Помечаем все значения как устаревшие (объект сменился)."""
    for key, _ in SCORE_MAP:
        results[key] = STALE
    results["final_score"] = 0
    results["score_ok"] = 0


class MODEL_OT_recheck(bpy.types.Operator):
    """Универсальный оператор пересчёта одного блока."""
    bl_idname  = "modelcheck.recheck"
    bl_label   = "Обновить пункт"
    block: bpy.props.StringProperty()

    def execute(self, context):
        obj = context.active_object
        if context.mode == 'EDIT_MESH':
            bpy.ops.object.mode_set(mode='OBJECT')
        if not obj or obj.type != 'MESH':
            self.report({'ERROR'}, 'Выберите Mesh объект')
            return {'CANCELLED'}

        results = _get_results(context)
        if results is None:
            self.report({'WARNING'}, 'Сначала выполните полную проверку')
            return {'CANCELLED'}

        # Проверяем, та ли модель
        checked_name = results.get("checked_obj_name", "")
        if checked_name != obj.name:
            # Объект сменился — помечаем всё устаревшим, обновляем только имя модели
            _invalidate_all(results)
            results["checked_obj_name"] = obj.name
            _recalc_score(results)
            context.scene.modelcheck_results = str(results)
            self.report({'WARNING'}, f'Объект сменился! Все пункты требуют пересчёта.')
            return {'FINISHED'}

        # Пересчитываем нужный блок
        block = self.block
        mesh = obj.data

        if block == "name":
            results.update(_compute_name(obj))

        elif block == "modifiers":
            results.update(_compute_modifiers(obj))

        elif block == "uv":
            results.update(_compute_uv(obj))

        elif block == "tris":
            bm = bmesh.new(); bm.from_mesh(mesh)
            results.update(_compute_tris(obj, bm)); bm.free()

        elif block == "ngons":
            bm = bmesh.new(); bm.from_mesh(mesh)
            results.update(_compute_ngons(bm)); bm.free()

        elif block == "geometry":
            bm = bmesh.new(); bm.from_mesh(mesh)
            results.update(_compute_geometry(obj, bm)); bm.free()

        elif block == "orphans":
            bm = bmesh.new(); bm.from_mesh(mesh)
            results.update(_compute_orphans(bm)); bm.free()

        elif block == "origin":
            results.update(_compute_origin(obj))

        elif block == "materials":
            results.update(_compute_materials(obj))

        elif block == "size":
            bm = bmesh.new(); bm.from_mesh(mesh)
            results.update(_compute_size(obj, bm)); bm.free()

        _recalc_score(results)
        context.scene.modelcheck_results = str(results)
        self.report({'INFO'}, f'✅ Пункт обновлён. Балл: {results["final_score"]}/100')
        return {'FINISHED'}


# ---------------------------------------------------------------------------
# UI Panel
# ---------------------------------------------------------------------------

class MODEL_PT_panel(bpy.types.Panel):
    bl_label      = "ModelCheck"
    bl_idname     = "MODEL_PT_panel"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category   = 'ModelCheck'

    def draw(self, context):
        layout = self.layout
        layout.operator("modelcheck.run", icon='CHECKMARK')

        data = context.scene.modelcheck_results
        if not data:
            return

        results = eval(data)

        score_total = results.get("score_total", 1) or 1
        pts_per_unit = 100.0 / score_total

        def pts(n_units=1):
            return round(pts_per_unit * n_units)

        def compact_box(title, icon='NONE'):
            box = layout.box()
            box.scale_y = 0.7
            box.label(text=title, icon=icon) if icon != 'NONE' else box.label(text=title)
            return box

        def score_row(col, text, ok, block_id, n_units=1):
            """Строка: иконка+текст (приглушённо) | балл | кнопка обновления."""
            stale = (ok == STALE)
            real_ok = (ok is True) and not stale

            p = pts(n_units)
            earned_str = "?" if stale else (f"+{p}" if real_ok else "+0")

            row = col.row(align=True)

            # Текст + иконка
            left = row.column()
            if not real_ok and not stale:
                left.alert = True
            left.active = False
            if stale:
                left.label(text=f"{text} — нужен пересчёт", icon='QUESTION')
            else:
                left.label(text=text, icon=status_icon(real_ok))

            # Балл
            score_col = row.column()
            if not real_ok and not stale:
                score_col.alert = True
            score_col.ui_units_x = 3
            score_col.alignment = 'RIGHT'
            score_col.label(text=earned_str)

            # Кнопка обновления
            btn = row.column()
            btn.ui_units_x = 1.4
            op = btn.operator("modelcheck.recheck", text="", icon='FILE_REFRESH')
            op.block = block_id

        # ── ИМЯ ─────────────────────────────────────────────────────────────
        box = compact_box("Имя", 'OBJECT_DATA')
        score_row(box, results["name"], results["name_ok"], "name")

        # ── МОДИФИКАТОРЫ ─────────────────────────────────────────────────────
        box = compact_box("Модификаторы", 'MODIFIER')
        score_row(box,
                  f"Непримененные модификаторы = {results['modifier_count']}",
                  results["modifiers_ok"], "modifiers")

        # ── UV ───────────────────────────────────────────────────────────────
        box = compact_box("UV развёртка", 'UV')
        if not results.get("has_uv"):
            score_row(box, f"UV: {results.get('uv_status','нет данных')}",
                      False, "uv")
        else:
            stretch = results["uv_stretch"]
            overlap = results["uv_overlap"]
            score_row(box, f"Искажения UV = {stretch:.1f}%",
                      results["uv_stretch_ok"], "uv")
            score_row(box,
                      "Пересечения UV = Корректно" if results["uv_overlap_ok"]
                      else f"Пересечения UV = {overlap:.1f}%",
                      results["uv_overlap_ok"], "uv")


        # ── N-ГОНЫ ───────────────────────────────────────────────────────────
        box = compact_box("N-гоны", 'MESH_DATA')
        text_ng = "N-гоны отсутствуют" if results["ngon_ok"] is True \
            else (f"Найдены N-гоны = {results['ngon_count']}" if results["ngon_ok"] is not STALE
                  else "N-гоны")
        score_row(box, text_ng, results["ngon_ok"], "ngons")

        # ── ГЕОМЕТРИЯ ─────────────────────────────────────────────────────
        box = compact_box("Геометрия", 'MESH_DATA')
        score_row(box,
                  "Самопересечения = не найдено" if results["self_intersection_ok"] is True
                  else f"Самопересечения = {results['self_intersection_count']}",
                  results["self_intersection_ok"], "geometry")

        score_row(box,
                  "Неманифолдная геометрия = корректно" if results["non_manifold_ok"] is True
                  else f"Неманифолдная геометрия = {results['non_manifold_count']}",
                  results["non_manifold_ok"], "geometry")

        score_row(box, f"Треугольников = {results['tris_count']}",
                  results["tris_ok"], "tris")

        # ── БЛУЖДАЮЩИЕ ВЕРШИНЫ/РЁБРА ─────────────────────────────────────────
        box = compact_box("Блуждающие вершины/рёбра", 'VERTEXSEL')
        text_ov = ("Блуждающие вершины отсутствуют" if results["orphan_verts_ok"] is True
                   else f"Блуждающие вершины = {results['orphan_verts_count']}")
        score_row(box, text_ov, results["orphan_verts_ok"], "orphans")

        text_oe = ("Блуждающие рёбра отсутствуют" if results["orphan_edges_ok"] is True
                   else f"Блуждающие рёбра = {results['orphan_edges_count']}")
        score_row(box, text_oe, results["orphan_edges_ok"], "orphans")

        # ── ОПОРНАЯ ТОЧКА ─────────────────────────────────────────────────────
        box = compact_box("Опорная точка", 'OBJECT_ORIGIN')
        text_or = ("Опорная точка в габаритах модели" if results["origin_ok"] is True
                   else "Опорная точка за пределами модели")
        score_row(box, text_or, results["origin_ok"], "origin")

        # ── МАТЕРИАЛЫ ─────────────────────────────────────────────────────────
        box = compact_box("Слоты и материалы", 'MATERIAL')
        if not results.get("has_materials"):
            for text, key in [
                ("Количество слотов = 0",                          "slots_ok"),
                ("Пустые слоты = слотов нет",                      "empty_ok"),
                ("Неиспользуемые материалы = материалов нет",      "unused_ok"),
                ("Проблемные имена материалов = материалов нет",   "material_names_ok"),
                ("Одинаковые материалы в слотах = материалов нет", "duplicate_ok"),
            ]:
                score_row(box, text, results.get(key, True), "materials")
        else:
            score_row(box, f"Количество слотов = {results['slots_count']}",
                      results["slots_ok"], "materials")
            score_row(box, f"Пустые слоты = {results['empty_slots']}",
                      results["empty_ok"], "materials")
            score_row(box, f"Неиспользуемые материалы = {results['unused_materials']}",
                      results["unused_ok"], "materials")
            score_row(box, f"Проблемные имена материалов = {results['bad_material_names']}",
                      results["material_names_ok"], "materials")
            score_row(box, f"Одинаковые материалы в слотах = {results['duplicate_materials']}",
                      results["duplicate_ok"], "materials")

        # ── РАЗМЕР ────────────────────────────────────────────────────────────
        box = compact_box("Размер", 'EMPTY_AXIS')
        dims = results["dims"]
        score_row(box,
                  f"Габариты В:{dims.z:.2f}м Г:{dims.x:.2f}м Ш:{dims.y:.2f}м",
                  results["size_ok"], "size")

        sx, sy, sz = results["scale"]
        if results["scale_ok"] is True:
            text_sc = ("Scale X,Y,Z = 1"
                       if abs(sx - 1.0) < 0.0001 and abs(sy - 1.0) < 0.0001 and abs(sz - 1.0) < 0.0001
                       else f"Scale X,Y,Z = {sx:.2f} Допустимо")
        else:
            text_sc = f"Scale X:{sx:.2f} Y:{sy:.2f} Z:{sz:.2f}"
        score_row(box, text_sc, results["scale_ok"], "size")

        # Элементы — информационно, без баллов и кнопки
        info_row = box.row(align=True)
        info_col = info_row.column(); info_col.active = False
        info_col.label(text=f"Количество элементов = {results['element_count']}",
                       icon='MESH_DATA')
        rc = info_row.column(); rc.ui_units_x = 3; rc.alignment = 'RIGHT'
        rc.label(text="—")
        info_row.column().ui_units_x = 1.4  # выравнивание под кнопку

        # ── ИТОГ ──────────────────────────────────────────────────────────────
        final_score = results['final_score']
        score_icon = 'CHECKMARK' if final_score >= 80 else ('HELP' if final_score >= 60 else 'ERROR')
        final_box = layout.box()
        final_box.label(text=f"Итоговая оценка модели: {final_score} / 100", icon=score_icon)


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------

classes = (
    MODEL_OT_check,
    MODEL_OT_recheck,
    MODEL_PT_panel,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.modelcheck_results = bpy.props.StringProperty()


def unregister():
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
    del bpy.types.Scene.modelcheck_results


if __name__ == "__main__":
    register()
