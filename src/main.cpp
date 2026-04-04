#include <algorithm>
#include <complex>
#include <filesystem>
#include <ios>
#include <iostream>

#include "Eigen/Dense"
#include "nlohmann/json.hpp"
#include "opencv2/opencv.hpp"

#include "mask.hpp"
#include "ply_stream.hpp"
#include "view.hpp"

// this defined the ground-plane for this dataset.
const Eigen::Vector3f ground_plane_point =
    Eigen::Vector3f(-112.66657257080078, -117.26902770996094, 29.7415714263916);

const Eigen::Vector3f ground_plane_normal = Eigen::Vector3f(
    -0.009972016332064267, 0.001650051087892894, -0.9999489168060939);

std::optional<Eigen::Vector3f>
intersect_ray_with_plane(const Ray &ray, const Eigen::Vector3f &o,
                         const Eigen::Vector3f &n) {
  // r = o + td
  // know o, know d, need t
  // n * (p - o) = 0 for any p on plane
  // t = n * (o - p) / (n * d)
  float denominator = n.dot(ray.direction);
  if (std::abs(denominator) < 1e-6) {
    return std::nullopt;
  }
  float t = n.dot(o - ray.origin) / denominator;
  if (t < 0) {
    return std::nullopt;
  }
  return ray.origin + t * ray.direction;
}

float get_z_from_plane(float x, float y, const Eigen::Vector3f &o,
                       const Eigen::Vector3f &n) {
  // take n * (p - o) = 0 and solve for p_z
  return o.z() - (n.x() * (x - o.x()) + n.y() * (y - o.y())) / n.z();
}

int main() {

  // load views from json file:
  std::vector<View> views =
      loadViewsFromJson(std::string(PROJECT_ROOT) + "/data/views.json");
  std::cout << "Loaded " << views.size() << " views" << std::endl;

  // example: print the first 3 views:
  for (int i = 0; i < 3; i++) {
    std::cout << "--------------------------------" << std::endl;
    std::cout << "View " << i << ": " << views[i].filename << std::endl;
    std::cout << "Intrinsic: " << views[i].intrinsic.K << std::endl;
    std::cout << "Image size: " << views[i].intrinsic.rows << "x"
              << views[i].intrinsic.cols << std::endl;
    std::cout << "Extrinsic: " << views[i].extrinsic.R << std::endl;
    std::cout << "Center: " << views[i].extrinsic.c.transpose() << std::endl;
    std::cout << "--------------------------------" << std::endl;
  }

  // example: load and print the mask for the first view:
  cv::Mat mask = loadMask(std::string(PROJECT_ROOT) + "/data/masks", views[0]);
  std::cout << "--------------------------------" << std::endl;
  std::cout << "loaded mask for view " << views[0].filename << " with size "
            << mask.size() << std::endl;
  std::cout << "number of non-zero pixels in mask: " << cv::countNonZero(mask)
            << std::endl;
  std::cout << "--------------------------------" << std::endl;

  // example: extract the boundary of the mask for the first view:
  MultiPolygon2D boundary = extractBoundary(mask);
  std::cout << "--------------------------------" << std::endl;
  std::cout << "Boundary of mask for view " << views[0].filename << ": "
            << boundary.size() << " polygons" << std::endl;
  // std::cout << bg::wkt(boundary) << std::endl;
  std::cout << "--------------------------------" << std::endl;

  // example: get the 3D ray for the central pixel in the first view:
  Ray ray = views[0].pixelToRay(views[0].intrinsic.cols / 2,
                                views[0].intrinsic.rows / 2);
  std::cout << "--------------------------------" << std::endl;
  std::cout << "3D ray for view " << views[0].filename
            << " at central pixel: " << std::endl;
  std::cout << "3D ray for central pixel: " << ray.direction.transpose()
            << std::endl;
  std::cout << "3D ray origin: " << ray.origin.transpose() << std::endl;
  std::cout << "--------------------------------" << std::endl;

  // // example: write a few points and line segments to a ply file:
  // PointPlyStream ply_stream(std::string(PROJECT_ROOT) +
  // "/output/pt_cloud.ply"); ply_stream.WriteHeader({"float x", "float y",
  // "float z", "uchar red", "uchar green", "uchar blue"}); ply_stream << 0.f <<
  // 0.f << 0.f << (unsigned char)255 << (unsigned char)0 << (unsigned char)0;
  // ply_stream << 100.f << 0.f << 0.f << (unsigned char)255 << (unsigned char)0
  // << (unsigned char)0; ply_stream << 100.f << 100.f << 0.f << (unsigned
  // char)255 << (unsigned char)0 << (unsigned char)0; ply_stream << 0.f <<
  // 100.f << 0.f << (unsigned char)255 << (unsigned char)0 << (unsigned char)0;
  // generate3DLineSegment({5, 5, 0}, Eigen::Vector3f(95, 95, 0), 1.f, 0, 255,
  // 0, ply_stream); generate3DLineSegment({50, 50, 0},
  // Eigen::Vector3f(50,50,100), 1.f, 0, 0, 255, ply_stream);

  // TODO: do your stuff here
  MultiPolygon2D twod_union;
  bool is_first_mask = true;
  for (size_t i = 0; i < views.size(); i++) {
    cv::Mat mask;
    mask = loadMask(std::string(PROJECT_ROOT) + "/data/masks", views[i]);
    cv::Mat kernel =
        cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(5, 5));
    cv::morphologyEx(mask, mask, cv::MORPH_CLOSE, kernel);
    cv::morphologyEx(mask, mask, cv::MORPH_OPEN, kernel);

    MultiPolygon2D pixel_boundary = extractBoundary(mask);
    MultiPolygon2D projected_polygons;
    for (const auto &poly : pixel_boundary) {
      Polygon2D projected_polygon;
      for (const auto &point : poly.outer()) {
        Ray ray = views[i].pixelToRay(point.get<0>(), point.get<1>());
        if (auto intersection = intersect_ray_with_plane(
                ray, ground_plane_point, ground_plane_normal);
            intersection) {
          bg::append(projected_polygon.outer(),
                     Point2D(intersection->x(), intersection->y()));
        }
      }

      if (!projected_polygon.outer().empty()) {
        auto first = projected_polygon.outer().front();
        auto last = projected_polygon.outer().back();
        if (first.get<0>() != last.get<0>() ||
            first.get<1>() != last.get<1>()) {
          bg::append(projected_polygon.outer(), first);
        }
      }
      bg::correct(projected_polygon);
      if (projected_polygon.outer().size() >= 4) {
        projected_polygons.push_back(projected_polygon);
      }
    }
    if (projected_polygons.empty())
      continue;
    if (is_first_mask) {
      twod_union = projected_polygons;
      is_first_mask = false;
    } else {
      MultiPolygon2D current_union;
      bg::union_(twod_union, projected_polygons, current_union);
      twod_union = current_union;
    }
  }
  std::filesystem::create_directories(std::string(PROJECT_ROOT) + "/output");
  std::string ply_path = std::string(PROJECT_ROOT) + "/output/union_mask.ply";
  PointPlyStream ply_stream(ply_path);
  ply_stream.WriteHeader({"float x", "float y", "float z", "uchar red",
                          "uchar green", "uchar blue"});
  float point_spacing = 0.5f;

  for (const auto &polygon : twod_union) {
    const auto &ring = polygon.outer();
    if (ring.empty())
      continue;
    for (size_t i = 0; i < ring.size() - 1; i++) {
      float x1 = ring[i].get<0>();
      float y1 = ring[i].get<1>();
      float z1 =
          get_z_from_plane(x1, y1, ground_plane_point, ground_plane_normal);
      Eigen::Vector3f p1(x1, y1, z1);
      float x2 = ring[i + 1].get<0>();
      float y2 = ring[i + 1].get<1>();
      float z2 =
          get_z_from_plane(x2, y2, ground_plane_point, ground_plane_normal);
      Eigen::Vector3f p2(x2, y2, z2);
      generate3DLineSegment(p1, p2, point_spacing, 0, 255, 0, ply_stream);
    }
  }
  std::cout << "exported to: " << ply_path << std::endl;

  return 0;
}
