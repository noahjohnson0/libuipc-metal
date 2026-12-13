#include "dispatch.h"
#include <backends/common/module.h>
#include <backends/common/sim_engine.h>
#include <uipc/backend/visitors/world_visitor.h>
#include <uipc/backend/engine_create_info.h>
#include <uipc/core/affine_body_state_accessor_feature.h>
#include <uipc/core/finite_element_state_accessor_feature.h>
#include <uipc/core/contact_system_feature.h>
#include <uipc/core/feature_collection.h>
#include <uipc/geometry/utils/mesh_partition.h>
#include <pybind11/stl.h>
#include <dlfcn.h>

namespace py = pybind11;
namespace fs = std::filesystem;

namespace uipc::backend::metal
{
namespace
{
template <class F>
auto with_python(F&& f)
{
    py::gil_scoped_acquire gil;
    try { return f(); }
    catch(const py::error_already_set& err) { throw SimEngineException(err.what()); }
}

struct Host
{
    py::object solver;
    ~Host()
    {
        if(solver) {
            py::gil_scoped_acquire gil;
            solver = {};
        }
    }

    template <class... Args> void call(const char* method, Args&&... args)
    {
        with_python([&] { solver.attr(method)(std::forward<Args>(args)...); });
    }
};

struct Fem : core::FiniteElementStateAccessorFeatureOverrider
{
    S<Host> host;
    explicit Fem(S<Host> h) : host(std::move(h)) {}
    SizeT get_vertex_count() override { return with_python([&]{return py::len(host->solver.attr("x"));}); }
    void do_copy_from(const geometry::SimplicialComplex& g) override { host->call("fem_state", &g, true); }
    void do_copy_to(geometry::SimplicialComplex& g) override { host->call("fem_state", &g, false); }
    void do_copy_position_to(BufferView, IndexT, SizeT) override { throw SimEngineException("Use geometry position access on the Metal engine"); }
    void do_copy_velocity_to(BufferView, IndexT, SizeT) override { throw SimEngineException("Use geometry velocity access on the Metal engine"); }
};

struct Abd : core::AffineBodyStateAccessorFeatureOverrider
{
    S<Host> host;
    explicit Abd(S<Host> h) : host(std::move(h)) {}
    SizeT get_body_count() override { return with_python([&]{return py::len(host->solver.attr("q"));}); }
    void do_copy_from(const geometry::SimplicialComplex& g) override { host->call("abd_state", &g, true); }
    void do_copy_to(geometry::SimplicialComplex& g) override { host->call("abd_state", &g, false); }
    void do_copy_transform_to(BufferView, IndexT, SizeT) override { throw SimEngineException("Use geometry transform access on the Metal engine"); }
    void do_copy_velocity_to(BufferView, IndexT, SizeT) override { throw SimEngineException("Use geometry velocity access on the Metal engine"); }
};

struct Contacts : core::ContactSystemFeatureOverrider
{
    S<Host> host;
    explicit Contacts(S<Host> h) : host(std::move(h)) {}
    vector<std::string> get_contact_primitive_types() const override
    {
        return {"PT+N","EE+N","PE+N","PP+N","PT+F","EE+F","PE+F","PP+F"};
    }
    void get_contact_gradient(std::string_view k, geometry::Geometry& g) override { host->call("contact_gradient", k, &g); }
    void get_contact_hessian(std::string_view, geometry::Geometry&) override { throw SimEngineException("Contact Hessian export unavailable"); }
    void get_contact_energy(std::string_view, geometry::Geometry&) override { throw SimEngineException("Contact energy export unavailable"); }
};

class Engine final : public backend::SimEngine
{
    S<Host> host = std::make_shared<Host>();
    bool host_newton;
    SizeT frame = 0;
    Json stats = Json::object();
public:
    explicit Engine(EngineCreateInfo* info) : backend::SimEngine(info),
        host_newton(info->config.value("metal_host_newton", false)) {}
private:
    void do_init(InitInfo&) override
    {
        if(!Py_IsInitialized()) throw SimEngineException("The Metal validation engine requires the Python frontend");
        with_python([&]{
            Dl_info info{};
            if(!dladdr(reinterpret_cast<void*>(&uipc_create_engine), &info))
                throw SimEngineException("Cannot locate Metal backend resources");
            fs::path dir = fs::path(info.dli_fname).parent_path();
            auto module = py::module_::import("runpy").attr("run_path")((dir/"cloth_engine.py").string());
            auto partition = py::cpp_function([](geometry::SimplicialComplex& cloth) {
                auto copy = std::static_pointer_cast<geometry::Geometry>(cloth.clone());
                auto* mesh = copy->as<geometry::SimplicialComplex>();
                if(!mesh->vertices().find<IndexT>("mesh_part"))
                    geometry::mesh_partition_linux_compatible(*mesh, 16);
                auto parts = mesh->vertices().find<IndexT>("mesh_part")->view();
                return std::vector<IndexT>(parts.begin(), parts.end());
            });
            host->solver = module["Solver"](world().scene(), metal_dispatcher(dir/"uipc.metallib"), partition, host_newton);
        });
        features().insert(std::make_shared<core::FiniteElementStateAccessorFeature>(std::make_shared<Fem>(host)));
        features().insert(std::make_shared<core::AffineBodyStateAccessorFeature>(std::make_shared<Abd>(host)));
        features().insert(std::make_shared<core::ContactSystemFeature>(std::make_shared<Contacts>(host)));
        world().animator().init();
        world().scene().begin_pending();
    }
    void do_advance() override
    {
        auto scene = world().scene();
        if(!scene.pending_geometries().empty() || !scene.pending_destroy_ids().empty())
            throw SimEngineException("Dynamic topology unsupported by the Metal engine");
        scene.solve_pending();
        world().animator().update();
        stats = with_python([&]{return Json::parse(py::str(py::module_::import("json").attr("dumps")(host->solver.attr("advance")())).cast<std::string>());});
        ++frame;
    }
    void do_retrieve() override { host->call("retrieve"); }
    void do_sync() override {}
    SizeT get_frame() const override { return frame; }
    Json do_frame_stats() const override { return stats; }
    bool do_dump(DumpInfo&) override { return false; }
    bool do_try_recover(RecoverInfo&) override { return false; }
    void do_apply_recover(RecoverInfo&) override {}
    void do_clear_recover(RecoverInfo&) override {}
};
}
}

UIPC_BACKEND_API EngineInterface* uipc_create_engine(EngineCreateInfo* info)
{
    return new uipc::backend::metal::Engine(info);
}

UIPC_BACKEND_API void uipc_destroy_engine(EngineInterface* engine)
{
    delete engine;
}
