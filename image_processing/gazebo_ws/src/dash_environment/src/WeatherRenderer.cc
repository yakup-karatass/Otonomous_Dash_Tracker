#include "WeatherRenderer.hh"
#include <cmath>
#include <gz/rendering/RenderingIface.hh>
#include <gz/rendering/RenderEngine.hh>
#include <gz/rendering/ogre2/Ogre2RenderPass.hh>
#include <gz/rendering/ogre2/Ogre2Camera.hh>
#include <OgreCamera.h>
#include <OgreDepthBuffer.h>
#include <OgreTextureUnitState.h>
#include <OgreHlmsSamplerblock.h>
#include <Compositor/Pass/PassScene/OgreCompositorPassSceneDef.h>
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
// Homogeneous fog uses scene depth for every opaque pixel, including elevated
// vehicles. The same native compositor is attached to viewport and RGB cameras.
class FogPass : public gz::rendering::Ogre2RenderPass {
 public:
  std::weak_ptr<gz::rendering::Camera> camera;
  double density{0};
  Ogre::MaterialPtr material;
  Ogre::CompositorPassSceneDef *depthPass=nullptr;
  void CreateRenderPass() override {
    if (!ogreCompositorNodeDefName.empty()) return;
    static unsigned counter=0;
    std::string name="DashFog_"+std::to_string(counter++);
    auto &programs=Ogre::HighLevelGpuProgramManager::getSingleton();
    auto fragment=programs.createProgram(name+"FS",Ogre::ResourceGroupManager::DEFAULT_RESOURCE_GROUP_NAME,"glsl",Ogre::GPT_FRAGMENT_PROGRAM);
    fragment->setSource(R"GLSL(#version 330
in block { vec2 uv0; } inPs;
uniform sampler2D RT, sceneDepth;
uniform float density, tangent, aspect;
uniform vec2 projectionAB;
out vec4 fragColor;
void main() {
  vec2 uv0=inPs.uv0;
  vec4 original=texture(RT,uv0);
  if (density<=0.0) { fragColor=original; return; }
  float z=texture(sceneDepth,uv0).r;
  float forwardDistance=abs(projectionAB.y/(z-projectionAB.x));
  vec2 offsets=(uv0-vec2(0.5))*2.0*tangent;
  offsets.y/=aspect;
  float distance=clamp(forwardDistance*sqrt(1.0+dot(offsets,offsets)),0.0,400.0);
  float transmission=exp(-density*distance);
  fragColor=vec4(mix(vec3(0.67,0.70,0.73),original.rgb,transmission),original.a);
})GLSL");
    fragment->load();
    material=Ogre::MaterialManager::getSingleton().getByName("GaussianNoise")->clone(name);
    auto *pass=material->getTechnique(0)->getPass(0);
    pass->setVertexProgram("GaussianNoiseVS");pass->setFragmentProgram(name+"FS");
    pass->getFragmentProgramParameters()->setNamedConstant("RT",0);
    pass->getFragmentProgramParameters()->setNamedConstant("sceneDepth",1);
    auto depthUnit=pass->createTextureUnitState();
    Ogre::HlmsSamplerblock depthSampler;
    depthSampler.mU=depthSampler.mV=depthSampler.mW=Ogre::TAM_CLAMP;
    depthSampler.mMinFilter=depthSampler.mMagFilter=Ogre::FO_POINT;
    depthSampler.mMipFilter=Ogre::FO_NONE;
    depthUnit->setSamplerblock(depthSampler);
    auto manager=Ogre::Root::getSingleton().getCompositorManager2();
    ogreCompositorNodeDefName=name+"Node";
    auto node=manager->addNodeDefinition(ogreCompositorNodeDefName);
    node->addTextureSourceName("input",0,Ogre::TextureDefinitionBase::TEXTURE_INPUT);
    node->addTextureSourceName("output",1,Ogre::TextureDefinitionBase::TEXTURE_INPUT);
    auto depth=node->addTextureDefinition("fogDepth");
    depth->format=Ogre::PFG_D32_FLOAT;
    depth->depthBufferId=Ogre::DepthBuffer::POOL_NON_SHAREABLE;
    depth->depthBufferFormat=Ogre::PFG_UNKNOWN;
    depth->textureFlags &= ~Ogre::TextureFlags::Uav;
    node->addRenderTextureView("fogDepth")->setForTextureDefinition("fogDepth",depth);
    node->setNumTargetPass(2);
    auto depthTarget=node->addTargetPass("fogDepth");
    depthTarget->setNumPasses(1);
    depthPass=static_cast<Ogre::CompositorPassSceneDef*>(depthTarget->addPass(Ogre::PASS_SCENE));
    depthPass->setAllLoadActions(Ogre::LoadAction::Clear);
    depthPass->mIncludeOverlays=false;
    depthPass->mEnableForwardPlus=false;
    depthPass->setLightVisibilityMask(0);
    auto target=node->addTargetPass("output");target->setNumPasses(1);
    auto quad=static_cast<Ogre::CompositorPassQuadDef*>(target->addPass(Ogre::PASS_QUAD));
    quad->mMaterialName=name;quad->addQuadTextureSource(0,"input");quad->addQuadTextureSource(1,"fogDepth");
    node->mapOutputChannel(0,"output");node->mapOutputChannel(1,"input");
  }
  void PreRender() override {
    auto cam=camera.lock(); if (!cam || !material) return;
    auto parameters=material->getTechnique(0)->getPass(0)->getFragmentProgramParameters();
    auto ogreCamera=std::dynamic_pointer_cast<gz::rendering::Ogre2Camera>(cam);
    if (!ogreCamera) return;
    parameters->setNamedConstant("projectionAB",ogreCamera->OgreCamera()->getProjectionParamsAB());
    parameters->setNamedConstant("density",static_cast<float>(density));
    parameters->setNamedConstant("tangent",static_cast<float>(std::tan(cam->HFOV().Radian()/2)));
    parameters->setNamedConstant("aspect",static_cast<float>(cam->AspectRatio()));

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
  scene->SetAmbientLight(mode==2 ? gz::math::Color(.14,.16,.20,1) : ambient);
  scene->SetBackgroundColor(mode==2 ? gz::math::Color(.012,.018,.035,1) : background);
  for (unsigned i=0;i<scene->LightCount();++i) {
    auto light=scene->LightByIndex(i);auto name=light->Name();
    if (!defaults.count(name)) defaults[name]={light->DiffuseColor(),light->SpecularColor(),light->Intensity()};
    auto saved=defaults.at(name);
    if (name.find("headlight")!=std::string::npos) {light->SetIntensity(mode==2 ? 1.5 : 0.);++headlightCount;}
    else if (name.find("sun")!=std::string::npos) light->SetIntensity(mode==2 ? .025 : saved.intensity);
  }
  headlights=headlightCount;
  applied.store(mode);
}
}
