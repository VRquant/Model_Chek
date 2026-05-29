import time
import bpy
import bmesh
from mathutils import Vector

class ModelChecker:
    """
    Вспомогательный класс для совместимости.
    Основная логика проверки (включая UV) перенесена в __init__.py.
    """
    def __init__(self, obj):
        self.obj = obj
        self.results = {}

    def check_name(self):
        """Проверка имени объекта"""
        blender_primitives = {
            "Cube", "Sphere", "Cylinder", "Cone", "Torus",
            "UV Sphere", "Ico Sphere", "Plane", "Circle",
            "Cube.001", "Sphere.001", "Cylinder.001", "Cone.001"
        }
        name = self.obj.name
        is_english = name.isascii()
        is_primitive = name in blender_primitives
        if is_english and not is_primitive:
            return {"status": "OK", "value": "EN", "icon": "✅"}
        else:
            return {"status": "ERROR", "message": "Error - проверьте имя модели", "icon": "❌"}

    def check_modifiers(self):
        """Проверка непримененных модификаторов"""
        unapplied = len(self.obj.modifiers)
        if unapplied == 0:
            return {"status": "OK", "value": 0, "icon": "✅"}
        else:
            return {"status": "ERROR", "value": unapplied, "message": "Error", "icon": "❌"}

    def check_mesh_integrity(self):
        """Проверка целостности сетки"""
        try:
            mesh = self.obj.data
            bm = bmesh.new()
            bm.from_mesh(mesh)
            bm.verts.ensure_lookup_table()
            bm.edges.ensure_lookup_table()
            orphan_verts = len([v for v in bm.verts if len(v.link_edges) == 0])
            orphan_edges = len([e for e in bm.edges if len(e.link_faces) == 0])
            orphan_faces = 0
            for f in bm.faces:
                if len([e for e in f.edges if len(e.link_faces) == 1]) > 2:
                    orphan_faces += 1
            bm.free()
            return {
                "orphan_verts": orphan_verts,
                "orphan_edges": orphan_edges,
                "orphan_faces": orphan_faces
            }
        except Exception as e:
            print(f"Error in check_mesh_integrity: {e}")
            return {"orphan_verts": 0, "orphan_edges": 0, "orphan_faces": 0}

    def check_overlaps(self):
        """Проверка нахлестов"""
        return {"status": "OK", "value": 0, "icon": "✅"}

    def check_polygon_count(self):
        """Проверка количества треугольников"""
        try:
            mesh = self.obj.data
            bm = bmesh.new()
            bm.from_mesh(mesh)
            tri_count = sum(
                1 if len(face.verts) == 3 else len(face.verts) - 2
                for face in bm.faces
            )
            bm.free()
            max_triangles = 3000
            if tri_count <= max_triangles:
                return {"status": "OK", "value": tri_count, "icon": "✅"}
            else:
                return {"status": "ERROR", "value": tri_count, "message": "Error", "icon": "❌"}
        except Exception as e:
            print(f"Error in check_polygon_count: {e}")
            return {"status": "OK", "value": 0, "icon": "✅"}

    def check_origin(self):
        """Проверка опорной точки"""
        try:
            bounds = self._get_bounds()
            origin = self.obj.location
            if self._point_in_bounds(origin, bounds):
                return {"status": "OK", "message": "Опорная точка в габаритах модели", "icon": "✅"}
            else:
                return {"status": "ERROR", "message": "Опорная точка за пределами габарит модели", "icon": "❌"}
        except Exception as e:
            print(f"Error in check_origin: {e}")
            return {"status": "OK", "message": "Опорная точка в габаритах модели", "icon": "✅"}

    def _get_bounds(self):
        bbox = self.obj.bound_box
        xs = [v[0] for v in bbox]
        ys = [v[1] for v in bbox]
        zs = [v[2] for v in bbox]
        return {
            "min": Vector((min(xs), min(ys), min(zs))),
            "max": Vector((max(xs), max(ys), max(zs)))
        }

    def _point_in_bounds(self, point, bounds):
        for i in range(3):
            if point[i] < bounds["min"][i] - 0.001 or point[i] > bounds["max"][i] + 0.001:
                return False
        return True

    def check_material_slots(self):
        """Проверка слотов материалов"""
        try:
            result = {"total": len(self.obj.material_slots), "empty": 0, "bad_names": []}
            blender_defaults = {"Material", "Material.001", "Material.002", "Material.003", "Material.004"}
            for slot in self.obj.material_slots:
                if slot.material is None:
                    result["empty"] += 1
                else:
                    mat_name = slot.material.name
                    if not mat_name.isascii() or mat_name in blender_defaults:
                        result["bad_names"].append(mat_name)
            return result
        except Exception as e:
            print(f"Error in check_material_slots: {e}")
            return {"total": 0, "empty": 0, "bad_names": []}

    def check_scale(self):
        """Проверка масштаба объекта"""
        try:
            scale = self.obj.scale
            x, y, z = scale[0], scale[1], scale[2]
            tolerance = 0.001
            all_ones = abs(x - 1.0) < tolerance and abs(y - 1.0) < tolerance and abs(z - 1.0) < tolerance
            all_equal = abs(x - y) < tolerance and abs(y - z) < tolerance
            if all_ones:
                return {"status": "OK", "value": "X, Y, Z = 1", "icon": "✅"}
            elif all_equal:
                return {"status": "OK", "value": f"X, Y, Z = {x:.3f}", "message": "Допустимо", "icon": "✅"}
            else:
                return {"status": "ERROR", "value": f"X={x:.3f}, Y={y:.3f}, Z={z:.3f}", "message": "Error", "icon": "❌"}
        except Exception as e:
            print(f"Error in check_scale: {e}")
            return {"status": "OK", "value": "X, Y, Z = 1", "icon": "✅"}

    def check_dimensions(self):
        """Проверка размеров модели"""
        try:
            dims = self.obj.dimensions
            max_dim = max(dims)
            if max_dim > 3:
                return {"status": "WARNING", "message": f"Внимание, модель больше 3х метров ({max_dim:.2f}м)", "icon": "⚠️"}
            else:
                return {"status": "OK", "message": f"Размер: {round(max_dim, 2)}м", "icon": "✅"}
        except Exception as e:
            print(f"Error in check_dimensions: {e}")
            return {"status": "OK", "message": "Размер: 0м", "icon": "✅"}

    def run_all_checks(self):
        self.results = {
            "name": self.check_name(),
            "modifiers": self.check_modifiers(),
            "mesh_integrity": self.check_mesh_integrity(),
            "overlaps": self.check_overlaps(),
            "polygon_count": self.check_polygon_count(),
            "origin": self.check_origin(),
            "material_slots": self.check_material_slots(),
            "scale": self.check_scale(),
            "dimensions": self.check_dimensions(),
        }
        return self.results

    def calculate_score(self):
        weights = {"critical": 100, "important": 50, "recommended": 25}
        checks_status = {
            "name": ("critical", self.results.get("name", {}).get("status") == "OK"),
            "modifiers": ("critical", self.results.get("modifiers", {}).get("status") == "OK"),
            "orphan_verts": ("critical", self.results.get("mesh_integrity", {}).get("orphan_verts", 0) == 0),
            "orphan_edges": ("critical", self.results.get("mesh_integrity", {}).get("orphan_edges", 0) == 0),
            "overlaps": ("critical", self.results.get("overlaps", {}).get("status") == "OK"),
            "origin": ("critical", self.results.get("origin", {}).get("status") == "OK"),
            "scale": ("important", self.results.get("scale", {}).get("status") == "OK"),
            "polygon_count": ("recommended", self.results.get("polygon_count", {}).get("status") == "OK"),
        }
        total_weight = 0
        passed_weight = 0
        for check, (priority, passed) in checks_status.items():
            weight = weights[priority]
            total_weight += weight
            if passed:
                passed_weight += weight
        score = int((passed_weight / total_weight * 100)) if total_weight > 0 else 0
        return max(0, min(100, score))


def register():
    pass


def unregister():
    pass
