#include "WeatherRenderer.hh"
#include <cmath>
#include <gz/rendering/RenderingIface.hh>
#include <gz/rendering/RenderEngine.hh>
#include <gz/rendering/ogre2/Ogre2RenderPass.hh>
#include <OgreRoot.h>
#include <OgreMaterialManager.h>
#include <OgreHighLevelGpuProgramManager.h>
#include <OgreHighLevelGpuProgram.h>
#include <OgreTechnique.h>
#include <OgrePass.h>
#include <Compositor/OgreCompositorManager2.h>
#include <Compositor/OgreCompositorNodeDef.h>
#include <Compositor/Pass/PassQuad/OgreCompositorPassQuadDef.h>

namespace dash {
// Homogeneous exponential fog on the flat-road scene, applied inside Ogre2 to
// every camera, including the GUI camera. Ground-intersection distance is exact
// for the road; elevated geometry uses its ground-ray distance approximation.
class FogPass : public gz::rendering::Ogre2RenderPass {
 public:
  std::weak_ptr<gz::rendering::Camera> camera;
  double density{0};
  Ogre::MaterialPtr material;
  void CreateRenderPass() override {
    if (!ogreCompositorNodeDefName.empty()) return;
    static unsigned counter=0;
    std::string name="DashFog_"+std::to_string(counter++);
    auto &programs=Ogre::HighLevelGpuProgramManager::getSingleton();
    auto fragment=programs.createProgram(name+"FS",Ogre::ResourceGroupManager::DEFAULT_RESOURCE_GROUP_NAME,"glsl",Ogre::GPT_FRAGMENT_PROGRAM);
    fragment->setSource(R"GLSL(#version 330
in block { vec2 uv0; } inPs;
uniform sampler2D RT;
uniform float density, tangent, aspect, height;
uniform vec3 forwardAxis, leftAxis, upAxis;
out vec4 fragColor;
void main() {
  vec2 uv0=inPs.uv0;
  vec3 ray=normalize(forwardAxis+leftAxis*((0.5-uv0.x)*2.0*tangent)+upAxis*((0.5-uv0.y)*2.0*tangent/aspect));
  float distance=ray.z < -0.0001 ? clamp(height/-ray.z,0.0,400.0) : 400.0;
  float transmission=exp(-density*distance);
  vec4 original=texture(RT,uv0);
  fragColor=vec4(mix(vec3(0.67,0.70,0.73),original.rgb,transmission),original.a);
})GLSL");
    fragment->load();
    material=Ogre::MaterialManager::getSingleton().getByName("GaussianNoise")->clone(name);
    auto *pass=material->getTechnique(0)->getPass(0);
    pass->setVertexProgram("GaussianNoiseVS");pass->setFragmentProgram(name+"FS");
    pass->getFragmentProgramParameters()->setNamedConstant("RT",0);
    auto manager=Ogre::Root::getSingleton().getCompositorManager2();
    ogreCompositorNodeDefName=name+"Node";
    auto node=manager->addNodeDefinition(ogreCompositorNodeDefName);
    node->addTextureSourceName("input",0,Ogre::TextureDefinitionBase::TEXTURE_INPUT);
    node->addTextureSourceName("output",1,Ogre::TextureDefinitionBase::TEXTURE_INPUT);
    node->setNumTargetPass(1);
    auto target=node->addTargetPass("output");target->setNumPasses(1);
    auto quad=static_cast<Ogre::CompositorPassQuadDef*>(target->addPass(Ogre::PASS_QUAD));
    quad->mMaterialName=name;quad->addQuadTextureSource(0,"input");
    node->mapOutputChannel(0,"output");node->mapOutputChannel(1,"input");
  }
  void PreRender() override {
    auto cam=camera.lock(); if (!cam || !material) return;
    auto parameters=material->getTechnique(0)->getPass(0)->getFragmentProgramParameters();
    auto pose=cam->WorldPose();
    auto axis=[&](const char *name,const gz::math::Vector3d &local) {
      auto v=pose.Rot().RotateVector(local);
      parameters->setNamedConstant(name,Ogre::Vector3(v.X(),v.Y(),v.Z()));
    };
    parameters->setNamedConstant("density",static_cast<float>(density));
    parameters->setNamedConstant("tangent",static_cast<float>(std::tan(cam->HFOV().Radian()/2)));
    parameters->setNamedConstant("aspect",static_cast<float>(cam->AspectRatio()));
    parameters->setNamedConstant("height",static_cast<float>(std::max(.1,pose.Pos().Z()-.04)));
    axis("forwardAxis",{1,0,0});axis("leftAxis",{0,1,0});axis("upAxis",{0,0,1});
  }
};

void WeatherRenderer::Render() {
  if (!scene) {
    for (const auto &name:gz::rendering::loadedEngines()) {
      auto engine=gz::rendering::engine(name);
      if (engine && engine->SceneCount()) {scene=engine->SceneByIndex(0);break;}
    }
    if (!scene || !scene->IsInitialized()) {scene.reset();return;}
    ambient=scene->AmbientLight();background=scene->BackgroundColor();
  }
  int mode=requested.load();
  for (unsigned i=0;i<scene->SensorCount();++i) {
    auto camera=std::dynamic_pointer_cast<gz::rendering::Camera>(scene->SensorByIndex(i));
    if (!camera) continue;
    auto pass=passes[camera->Id()].lock();
    if (!pass) {
      pass=std::make_shared<FogPass>();pass->camera=camera;
      passes[camera->Id()]=pass;camera->AddRenderPass(pass);
    }
    pass->density=mode==1 ? .025 : 0.;
  }
  cameras=passes.size();
  int headlightCount=0;
  scene->SetAmbientLight(mode==2 ? gz::math::Color(.08,.09,.13,1) : ambient);
  scene->SetBackgroundColor(mode==2 ? gz::math::Color(.012,.018,.035,1) : background);
  for (unsigned i=0;i<scene->LightCount();++i) {
    auto light=scene->LightByIndex(i);auto name=light->Name();
    if (!defaults.count(name)) defaults[name]={light->DiffuseColor(),light->SpecularColor(),light->Intensity()};
    auto saved=defaults.at(name);
    if (name.find("headlight")!=std::string::npos) {light->SetIntensity(mode==2 ? 8. : 0.);++headlightCount;}
    else if (name.find("sun")!=std::string::npos) light->SetIntensity(mode==2 ? .025 : saved.intensity);
  }
  headlights=headlightCount;
  applied.store(mode);
}
}
